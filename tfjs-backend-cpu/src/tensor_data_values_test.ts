/**
 * @license
 * Copyright 2021 Google LLC. All Rights Reserved.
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

import {requireComplexTensorInfos, requireTensorDataValues} from './tensor_data_values';
import {transpose} from './kernels/Transpose';
import {imag} from './kernels/Imag';
import {real} from './kernels/Real';
import {gatherNd} from './kernels/GatherNd';
import {cropAndResize} from './kernels/CropAndResize';
import {fusedConv2D} from './kernels/FusedConv2D';
import {draw} from './kernels/Draw';
import {unpack} from './kernels/Unpack';
import {splitV} from './kernels/SplitV';
import {leakyRelu} from './kernels/LeakyRelu';
import {multinomial} from './kernels/Multinomial';
import {MathBackendCPU} from './backend_cpu';
import {bincountImpl} from './kernels/Bincount_impl';
import {denseBincount} from './kernels/DenseBincount';
import {oneHot} from './kernels/OneHot';
import {all} from './kernels/All';
import {any as anyReduction} from './kernels/Any';
import {min} from './kernels/Min';
import {max} from './kernels/Max';
import {batchNorm} from './kernels/BatchNorm';
import {select} from './kernels/Select';
import {concatImpl} from './kernels/Concat_impl';
import {createSimpleUnaryImpl} from './utils/unary_impl';
import {unaryKernelFunc, unaryKernelFuncFromImpl} from './utils/unary_utils';
import {fusedDepthwiseConv2D} from './kernels/FusedDepthwiseConv2D';
import {applyActivation} from './utils/fused_utils';
import type {FusedDepthwiseConv2DAttrs, KernelAttributes, NamedAttrMap, TensorInfo} from '@tensorflow/tfjs-core';
import {staticRegexReplaceImpl} from './kernels/StaticRegexReplace';
import {step} from './kernels/Step';
import {clipByValue} from './kernels/ClipByValue';
import {maxPoolWithArgmaxConfig} from './kernels/MaxPoolWithArgmax';
import {createSimpleBinaryKernelImpl} from './utils/binary_impl';
import {addComplexImpl} from './kernels/Add';
import {equal} from './kernels/Equal';
import {eluGrad} from './kernels/EluGrad';
import {padV2} from './kernels/PadV2';
import {searchSortedImpl} from './kernels/SearchSorted_impl';
import {cumsum} from './kernels/Cumsum';
import {cumprod} from './kernels/Cumprod';
import {mirrorPad} from './kernels/MirrorPad';
import {depthToSpace} from './kernels/DepthToSpace';
import {concat, concatConfig} from './kernels/Concat';
import {addN, addNConfig} from './kernels/AddN';
import {pack} from './kernels/Pack';
import {einsum} from './kernels/Einsum';
import {expandDims} from './kernels/ExpandDims';
import {unsortedSegmentSum, unsortedSegmentSumConfig} from './kernels/UnsortedSegmentSum';
import {flipLeftRightConfig} from './kernels/FlipLeftRight';
import {imageDimensions, matrixBatchStrides, matrixDimensions, rankFiveStrides, spatialStrides2D} from './cpu_util';
import {batchMatMul} from './kernels/BatchMatMul';
import {scatterNd} from './kernels/ScatterNd';
import {sparseToDense} from './kernels/SparseToDense';
import {gatherV2Impl} from './kernels/GatherV2_impl';
import {maxPoolWithArgmaxImpl} from './kernels/MaxPoolWithArgmax_impl';
import {tileImpl} from './kernels/Tile_impl';
import {backend_util, buffer, test_util} from '@tensorflow/tfjs-core';
import {negImpl} from './kernels/Neg';
import {stringSplit} from './kernels/StringSplit';
import {sparseFillEmptyRows} from './kernels/SparseFillEmptyRows';
import {stringToHashBucketFastImpl} from './kernels/StringToHashBucketFast_impl';
import {sum} from './kernels/Sum';
import {simpleAbsImpl} from './kernels/Abs';
import {prodImpl} from './kernels/Prod';
import {linSpaceImpl} from './kernels/LinSpace_impl';
import {rangeImpl, rangeTensor} from './kernels/Range_impl';
import {range, rangeConfig} from './kernels/Range';
import {fill, fillConfig} from './kernels/Fill';
import {linSpace, linSpaceConfig} from './kernels/LinSpace';
import {conv2D} from './kernels/Conv2D';
import {conv2DBackpropInput} from './kernels/Conv2DBackpropInput';
import {conv3D} from './kernels/Conv3D';
import {conv3DBackpropFilterV2} from './kernels/Conv3DBackpropFilterV2';
import {conv3DBackpropInputV2} from './kernels/Conv3DBackpropInputV2';
import {depthwiseConv2dNative} from './kernels/DepthwiseConv2dNative';
import {dwConv2dInputGrad} from './kernels/DepthwiseConv2dInputGrad';
import {argMin} from './kernels/ArgMin';
import {argMax} from './kernels/ArgMax';
import {complex} from './kernels/Complex';
import {fft} from './kernels/FFT';
import {ifft} from './kernels/IFFT';
import {avgPool} from './kernels/AvgPool';
import {maxPool} from './kernels/MaxPool';
import {avgPool3D} from './kernels/AvgPool3D';
import {maxPool3D} from './kernels/MaxPool3D';
import {avgPool3DGrad} from './kernels/AvgPool3DGrad';
import {maxPool3DGrad} from './kernels/MaxPool3DGrad';
import {resizeBilinear} from './kernels/ResizeBilinear';
import {resizeNearestNeighbor} from './kernels/ResizeNearestNeighbor';
import {resizeBilinearGrad} from './kernels/ResizeBilinearGrad';
import {resizeNearestNeighborGrad} from './kernels/ResizeNearestNeighborGrad';
import {nonMaxSuppressionV3} from './kernels/NonMaxSuppressionV3';
import {nonMaxSuppressionV4} from './kernels/NonMaxSuppressionV4';
import {nonMaxSuppressionV5} from './kernels/NonMaxSuppressionV5';
import {dilation2DConfig} from './kernels/Dilation2D';
import {dilation2DBackpropInputConfig} from './kernels/Dilation2DBackpropInput';
import {dilation2DBackpropFilterConfig} from './kernels/Dilation2DBackpropFilter';

import {stringNGramsImpl} from './kernels/StringNGrams_impl';
import {stringNGrams} from './kernels/StringNGrams';
import {stringSplitImpl} from './kernels/StringSplit_impl';
import {sparseReshapeImpl} from './kernels/SparseReshape_impl';
import {sparseSegmentReductionImpl} from './kernels/SparseSegmentReduction_impl';
import {sparseSegmentSum} from './kernels/SparseSegmentSum';
import {sparseSegmentMean} from './kernels/SparseSegmentMean';
import {uniqueImpl} from './kernels/Unique_impl';
import {topKImpl} from './kernels/TopK_impl';
import {raggedRangeImpl} from './kernels/RaggedRange_impl';
import {raggedGatherImpl} from './kernels/RaggedGather_impl';
import {raggedTensorToTensorImpl} from './kernels/RaggedTensorToTensor_impl';
import {sparseFillEmptyRowsImpl} from './kernels/SparseFillEmptyRows_impl';

describe('CPU tensor storage payload', () => {
  it('preserves ordered registration identity and AddN operand order', () => {
    const backend = new MathBackendCPU();
    const a = backend.makeTensorInfo([2], 'float32', new Float32Array([1, 2]));
    const b = backend.makeTensorInfo([2], 'float32', new Float32Array([3, 4]));
    const inputs = [a, b, a];
    expect(addNConfig.kernelFunc).toBe(addN);
    expect(concatConfig.kernelFunc).toBe(concat);
    const result = addN({inputs, backend});
    expect(Array.from(backend.requireValues(result.dataId) as Float32Array))
        .toEqual([5, 8]);
    expect(inputs).toEqual([a, b, a]);
    expect(() => addNConfig.kernelFunc({inputs: {}, backend: {}}))
        .toThrowError('AddN requires a MathBackendCPU backend.');
    expect(() => concatConfig.kernelFunc({inputs: {}, backend}))
        .toThrowError('Concat requires a number axis attribute.');
    expect(() => concatConfig.kernelFunc({inputs: {}, backend, attrs: {axis: '0'}}))
        .toThrowError('Concat requires a number axis attribute.');
    expect(() => addNConfig.kernelFunc({inputs: {x: a}, backend}))
        .toThrowError('Ordered kernel inputs must be an array.');
    expect(() => addN({inputs: {x: a}, backend})).toThrowError(
        'Ordered kernel inputs must be an array.');
    [a, b, result].forEach(t => backend.disposeIntermediateTensorInfo(t));
    expect(backend.numDataIds()).toBe(0);
  });

  it('preserves the numeric array identity, including zero and NaN', () => {
    const values = new Float32Array([0, NaN, -2]);
    expect(requireTensorDataValues({values, dtype: 'float32', refCount: 1})).toBe(values);
  });

  it('accepts empty numeric payloads', () => {
    const values = new Int32Array(0);
    expect(requireTensorDataValues({values, dtype: 'int32', refCount: 1})).toBe(values);
  });

  it('preserves encoded string arrays without conversion', () => {
    const values = [new Uint8Array([65]), new Uint8Array(0)];
    expect(requireTensorDataValues({values, dtype: 'string', refCount: 1})).toBe(values);
  });

  it('rejects a complex container without a direct payload', () => {
    expect(() => requireTensorDataValues({dtype: 'complex64', refCount: 1}))
        .toThrowError('CPU tensor data has no stored values.');
  });
});

describe('CPU complex tensor storage', () => {
  it('preserves the owned component records', () => {
    const real = {dataId: {}, shape: [1], dtype: 'float32' as const};
    const imag = {dataId: {}, shape: [1], dtype: 'float32' as const};
    const parts = {real, imag};
    expect(requireComplexTensorInfos({dtype: 'complex64', refCount: 1,
      complexTensorInfos: parts})).toBe(parts);
  });

  it('rejects missing component ownership', () => {
    expect(() => requireComplexTensorInfos({dtype: 'complex64', refCount: 1}))
        .toThrowError('CPU tensor data has no complex components.');
  });
});

describe('shared CPU pooling dispatch', () => {
  it('retains distinct 2D reductions and the unit-filter identity path', () => {
    const backend = new MathBackendCPU();
    const x = backend.makeTensorInfo([1, 2, 2, 1], 'float32',
        new Float32Array([1, 2, 3, 4]));
    const args = {inputs: {x}, backend, attrs: {
      filterSize: 2, strides: 1, pad: 'valid' as const
    }};
    const avg = avgPool(args);
    const max = maxPool(args);
    const identity = maxPool({...args, attrs: {...args.attrs, filterSize: 1}});
    expect(avg.shape).toEqual([1, 1, 1, 1]);
    expect(max.shape).toEqual(avg.shape);
    expect(avg.dtype).toBe('float32');
    expect(max.dtype).toBe('float32');
    expect(backend.readSync(avg.dataId)).toEqual(new Float32Array([2.5]));
    expect(backend.readSync(max.dataId)).toEqual(new Float32Array([4]));
    expect(identity.dataId).toBe(x.dataId);
    expect(backend.refCount(x.dataId)).toBe(2);
    backend.disposeData(identity.dataId);
    backend.disposeData(x.dataId);
    backend.disposeData(avg.dataId);
    backend.disposeData(max.dataId);
  });

  it('keeps the independent 3D reduction and output shape', () => {
    const backend = new MathBackendCPU();
    const x = backend.makeTensorInfo([1, 2, 2, 2, 1], 'float32',
        new Float32Array([1, 2, 3, 4, 5, 6, 7, 8]));
    const args = {inputs: {x}, backend, attrs: {filterSize: 2, strides: 1,
      pad: 'valid' as const, dataFormat: 'NDHWC' as const}};
    const avg = avgPool3D(args);
    const max = maxPool3D(args);
    expect(avg.shape).toEqual([1, 1, 1, 1, 1]);
    expect(max.shape).toEqual(avg.shape);
    expect(avg.dtype).toBe('float32');
    expect(max.dtype).toBe('float32');
    expect(backend.readSync(avg.dataId)).toEqual(new Float32Array([4.5]));
    expect(backend.readSync(max.dataId)).toEqual(new Float32Array([8]));
    backend.disposeData(x.dataId);
    backend.disposeData(avg.dataId);
    backend.disposeData(max.dataId);
  });
});

describe('shared CPU extremum index and Fourier dispatch', () => {
  it('retains first ties, NaN behaviour and non-innermost axis reduction', () => {
    const backend = new MathBackendCPU();
    const x = backend.makeTensorInfo([3, 2], 'float32',
        new Float32Array([2, NaN, 2, 1, 0, 4]));
    const args = {inputs: {x}, backend, attrs: {axis: 0}};
    const min = argMin(args);
    const max = argMax(args);
    expect(min.shape).toEqual([2]);
    expect(max.dtype).toBe('int32');
    expect(backend.readSync(min.dataId)).toEqual(new Int32Array([2, 0]));
    expect(backend.readSync(max.dataId)).toEqual(new Int32Array([0, 0]));
    expect(backend.refCount(x.dataId)).toBe(1);
    backend.disposeData(min.dataId);
    backend.disposeData(max.dataId);
    backend.disposeData(x.dataId);
    expect(backend.numDataIds()).toBe(0);
  });

  it('restores batched shape and distinguishes forward from inverse FFT', () => {
    const backend = new MathBackendCPU();
    const shape = [2, 1, 2];
    const real = backend.makeTensorInfo(shape, 'float32',
        new Float32Array([1, 2, 3, 4]));
    const imag = backend.makeTensorInfo(shape, 'float32',
        new Float32Array(4));
    const input = complex({inputs: {real, imag}, backend});
    const forward = fft({inputs: {input}, backend});
    const inverse = ifft({inputs: {input: forward}, backend});
    expect(forward.shape).toEqual(shape);
    expect(inverse.shape).toEqual(shape);
    const expectedForward = [3, 0, -1, 0, 7, 0, -1, 0];
    const expectedInverse = [1, 0, 2, 0, 3, 0, 4, 0];
    const forwardValues = backend.readSync(forward.dataId);
    const inverseValues = backend.readSync(inverse.dataId);
    expect(forwardValues.length).toBe(expectedForward.length);
    expect(inverseValues.length).toBe(expectedInverse.length);
    expectedForward.forEach((value, index) => {
      expect(Number(test_util.requiredTestElement(forwardValues, index))).toBeCloseTo(value, 5);
    });
    expectedInverse.forEach((value, index) => {
      expect(Number(test_util.requiredTestElement(inverseValues, index))).toBeCloseTo(value, 5);
    });
    expect(backend.refCount(input.dataId)).toBe(1);
    [inverse, forward, input, real, imag].forEach(t => backend.disposeData(t.dataId));
    expect(backend.numDataIds()).toBe(0);
  });
});

describe('shared CPU resize geometry', () => {
  it('preserves distinct aligned interpolation and gradient accumulation', () => {
    const backend = new MathBackendCPU();
    const images = backend.makeTensorInfo([1, 2, 2, 1], 'float32',
        new Float32Array([1, 2, 3, 4]));
    const dy = backend.makeTensorInfo([1, 3, 3, 1], 'float32',
        new Float32Array(9).fill(1));
    const size: [number, number] = [3, 3];
    const attrs = {size, alignCorners: true, halfPixelCenters: false};
    const args = {inputs: {images}, backend, attrs};
    const bilinear = resizeBilinear(args);
    const nearest = resizeNearestNeighbor(args);
    const gradArgs = {inputs: {images, dy}, backend, attrs};
    const bilinearGrad = resizeBilinearGrad(gradArgs);
    const nearestGrad = resizeNearestNeighborGrad(gradArgs);
    expect(bilinear.shape).toEqual([1, 3, 3, 1]);
    expect(nearest.shape).toEqual(bilinear.shape);
    expect(backend.readSync(bilinear.dataId)).toEqual(
        new Float32Array([1, 1.5, 2, 2, 2.5, 3, 3, 3.5, 4]));
    expect(backend.readSync(nearest.dataId)).toEqual(
        new Float32Array([1, 2, 2, 3, 4, 4, 3, 4, 4]));
    expect(backend.readSync(bilinearGrad.dataId)).toEqual(
        new Float32Array([2.25, 2.25, 2.25, 2.25]));
    expect(backend.readSync(nearestGrad.dataId)).toEqual(
        new Float32Array([1, 2, 2, 4]));
    [images, dy, bilinear, nearest, bilinearGrad, nearestGrad]
        .forEach(t => backend.disposeData(t.dataId));
    expect(backend.numDataIds()).toBe(0);
  });

  it('preserves singleton output geometry and half-pixel differences', () => {
    const backend = new MathBackendCPU();
    const images = backend.makeTensorInfo([1, 2, 2, 1], 'float32',
        new Float32Array([1, 2, 3, 4]));
    const size: [number, number] = [1, 1];
    const args = {inputs: {images}, backend,
      attrs: {size, alignCorners: false, halfPixelCenters: true}};
    const bilinear = resizeBilinear(args);
    const nearest = resizeNearestNeighbor(args);
    const aligned = resizeBilinear({...args,
      attrs: {size, alignCorners: true, halfPixelCenters: false}});
    expect(backend.readSync(bilinear.dataId)).toEqual(new Float32Array([2.5]));
    expect(backend.readSync(nearest.dataId)).toEqual(new Float32Array([4]));
    expect(backend.readSync(aligned.dataId)).toEqual(new Float32Array([1]));
    [images, bilinear, nearest, aligned].forEach(t => backend.disposeData(t.dataId));
    expect(backend.numDataIds()).toBe(0);
  });
});

describe('shared CPU non-maximum suppression preparation', () => {
  it('preserves indices, padded count, scores and input ownership', () => {
    const backend = new MathBackendCPU();
    const boxes = backend.makeTensorInfo([3, 4], 'float32',
        new Float32Array([0, 0, 1, 1, 0, 0, 1, 1, 2, 2, 3, 3]));
    const scores = backend.makeTensorInfo([3], 'float32',
        new Float32Array([0.9, 0.8, 0.7]));
    const attrs = {maxOutputSize: 3, iouThreshold: 0.5, scoreThreshold: 0};
    const args = {inputs: {boxes, scores}, backend, attrs};
    const indices = nonMaxSuppressionV3(args);
    const [padded, count] = nonMaxSuppressionV4({...args,
      attrs: {...attrs, padToMaxOutputSize: true}});
    const [scored, selectedScores] = nonMaxSuppressionV5({...args,
      attrs: {...attrs, softNmsSigma: 0}});
    expect(indices.dtype).toBe('int32');
    expect(indices.shape).toEqual([2]);
    expect(padded.shape).toEqual([3]);
    expect(count.shape).toEqual([]);
    expect(selectedScores.dtype).toBe('float32');
    expect(backend.readSync(indices.dataId)).toEqual(new Int32Array([0, 2]));
    expect(backend.readSync(padded.dataId)).toEqual(new Int32Array([0, 2, 0]));
    expect(backend.readSync(count.dataId)).toEqual(new Int32Array([2]));
    expect(backend.readSync(scored.dataId)).toEqual(new Int32Array([0, 2]));
    expect(backend.readSync(selectedScores.dataId)).toEqual(
        new Float32Array([0.9, 0.7]));
    expect(backend.refCount(boxes.dataId)).toBe(1);
    expect(backend.refCount(scores.dataId)).toBe(1);
    [boxes, scores, indices, padded, count, scored, selectedScores]
        .forEach(t => backend.disposeData(t.dataId));
    expect(backend.numDataIds()).toBe(0);
  });
});

describe('shared CPU 3D pooling gradient traversal', () => {
  it('accumulates overlapping average and maximum windows differently', () => {
    const backend = new MathBackendCPU();
    const input = backend.makeTensorInfo([1, 1, 1, 3, 1], 'float32',
        new Float32Array([1, 3, 2]));
    const dy = backend.makeTensorInfo([1, 1, 1, 2, 1], 'float32',
        new Float32Array([2, 4]));
    const filterSize: [number, number, number] = [1, 1, 2];
    const args = {inputs: {input, dy}, backend,
      attrs: {filterSize, strides: 1, pad: 'valid' as const}};
    const avg = avgPool3DGrad(args);
    const output = maxPool3D({inputs: {x: input}, backend,
      attrs: {...args.attrs, dataFormat: 'NDHWC'}});
    expect(output.shape).toEqual(dy.shape);
    expect(backend.readSync(output.dataId)).toEqual(new Float32Array([3, 3]));
    const max = maxPool3DGrad({...args, inputs: {input, dy, output}});
    expect(avg.shape).toEqual(input.shape);
    expect(max.shape).toEqual(input.shape);
    expect(backend.readSync(avg.dataId)).toEqual(new Float32Array([1, 3, 2]));
    expect(backend.readSync(max.dataId)).toEqual(new Float32Array([0, 6, 0]));
    const nanDy = backend.makeTensorInfo(dy.shape, 'float32',
        new Float32Array([NaN, 4]));
    const nanMax = maxPool3DGrad({...args, inputs: {input, dy: nanDy, output}});
    expect(backend.readSync(nanMax.dataId)).toEqual(
        new Float32Array([0, NaN, 0]));
    expect(backend.refCount(output.dataId)).toBe(1);
    [input, dy, output, avg, max, nanDy, nanMax]
        .forEach(t => backend.disposeData(t.dataId));
    expect(backend.numDataIds()).toBe(0);
  });
});

describe('checked CPU matrix and convolution geometry', () => {
  it('retains zero strides and dimensions and rejects missing coordinates', () => {
    expect(matrixDimensions([4, 0, 3])).toEqual([0, 3]);
    expect(matrixBatchStrides([0, 3])).toEqual([0, 3]);
    expect(spatialStrides2D([0, 6, 2], true)).toEqual([0, 6, 2, 1]);
    expect(spatialStrides2D([0, 6, 2], false)).toEqual([0, 2, 1, 6]);
    expect(() => matrixDimensions([3])).toThrowError();
    expect(() => matrixBatchStrides([3])).toThrowError();
    expect(() => spatialStrides2D([3, 2], true)).toThrowError();
  });

  it('multiplies rectangular matrices with each transpose combination', () => {
    const backend = new MathBackendCPU();
    const a = backend.makeTensorInfo([2, 3], 'float32',
        new Float32Array([1, 2, 3, 4, 5, 6]));
    const b = backend.makeTensorInfo([3, 2], 'float32',
        new Float32Array([7, 8, 9, 10, 11, 12]));
    const at = backend.makeTensorInfo([3, 2], 'float32',
        new Float32Array([1, 4, 2, 5, 3, 6]));
    const bt = backend.makeTensorInfo([2, 3], 'float32',
        new Float32Array([7, 9, 11, 8, 10, 12]));
    for (const transposeA of [false, true]) {
      for (const transposeB of [false, true]) {
        const out = batchMatMul({backend, inputs: {
          a: transposeA ? at : a, b: transposeB ? bt : b
        }, attrs: {transposeA, transposeB}});
        expect(out.shape).toEqual([2, 2]);
        expect(backend.readSync(out.dataId)).toEqual(
            new Float32Array([58, 64, 139, 154]));
        backend.disposeData(out.dataId);
      }
    }
    [a, b, at, bt].forEach(t => {
      expect(backend.refCount(t.dataId)).toBe(1);
      backend.disposeData(t.dataId);
    });
    expect(backend.numDataIds()).toBe(0);
  });

  it('preserves forward and input-gradient convolution in both layouts', () => {
    const backend = new MathBackendCPU();
    const inputShape: [number, number, number, number] = [1, 2, 2, 2];
    const filter = backend.makeTensorInfo([1, 1, 2, 1], 'float32',
        new Float32Array([2, 3]));
    const layouts: Array<'NHWC'|'NCHW'> = ['NHWC', 'NCHW'];
    for (const dataFormat of layouts) {
      const channelsLast = dataFormat === 'NHWC';
      const x = backend.makeTensorInfo(inputShape, 'float32', new Float32Array(
          channelsLast ? [1, 10, 2, 20, 3, 30, 4, 40] :
                         [1, 2, 3, 4, 10, 20, 30, 40]));
      const dy = backend.makeTensorInfo(
          channelsLast ? [1, 2, 2, 1] : [1, 1, 2, 2], 'float32',
          new Float32Array([1, 2, 3, 4]));
      const attrs = {strides: 1, pad: 'valid' as const, dataFormat};
      const y = conv2D({inputs: {x, filter}, backend,
        attrs: {...attrs, dilations: 1}});
      const dx = conv2DBackpropInput({inputs: {dy, filter}, backend,
        attrs: {...attrs, inputShape}});
      expect(y.shape).toEqual(dy.shape);
      expect(backend.readSync(y.dataId)).toEqual(
          new Float32Array([32, 64, 96, 128]));
      expect(dx.shape).toEqual(inputShape);
      expect(backend.readSync(dx.dataId)).toEqual(new Float32Array(
          channelsLast ? [2, 3, 4, 6, 6, 9, 8, 12] :
                         [2, 4, 6, 8, 3, 6, 9, 12]));
      [x, dy, y, dx].forEach(t => backend.disposeData(t.dataId));
    }
    expect(backend.refCount(filter.dataId)).toBe(1);
    backend.disposeData(filter.dataId);
    expect(backend.numDataIds()).toBe(0);
  });
});

describe('checked CPU volumetric and depthwise geometry', () => {
  it('retains volumetric and image dimensions including zero', () => {
    expect(rankFiveStrides([0, 6, 3, 1])).toEqual([0, 6, 3, 1]);
    expect(imageDimensions([2, 0, 3, 1])).toEqual([2, 0, 3, 1]);
    expect(() => rankFiveStrides([6, 3, 1])).toThrowError();
    expect(() => imageDimensions([2, 3, 1])).toThrowError();
    expect(() => matrixDimensions([3])).toThrowError(
        'Matrix shape must have two trailing dimensions.');
    expect(() => matrixBatchStrides(new Array<number>(2))).toThrowError(
        'Matrix batch must have two explicit strides.');
    expect(() => rankFiveStrides(new Array<number>(4))).toThrowError(
        'Rank-five tensor must have four explicit strides.');
    expect(() => imageDimensions(new Array<number>(4))).toThrowError(
        'Image shape must have four dimensions.');
    expect(matrixDimensions([NaN, 0])).toEqual([NaN, 0]);
  });

  it('preserves volumetric forward, input gradient and filter gradient', () => {
    const backend = new MathBackendCPU();
    const inputShape: [number, number, number, number, number] =
        [1, 2, 1, 2, 1];
    const filterShape: [number, number, number, number, number] =
        [1, 1, 1, 1, 1];
    const x = backend.makeTensorInfo(inputShape, 'float32',
        new Float32Array([1, 2, 3, 4]));
    const filter = backend.makeTensorInfo(filterShape, 'float32',
        new Float32Array([2]));
    const dy = backend.makeTensorInfo(inputShape, 'float32',
        new Float32Array([1, 2, 3, 4]));
    const attrs = {strides: 1, pad: 'valid' as const};
    const y = conv3D({inputs: {x, filter}, backend,
      attrs: {...attrs, dilations: 1, dataFormat: 'NDHWC'}});
    const dx = conv3DBackpropInputV2({inputs: {dy, filter}, backend,
      attrs: {...attrs, inputShape}});
    const dw = conv3DBackpropFilterV2({inputs: {x, dy}, backend,
      attrs: {...attrs, filterShape}});
    expect(y.shape).toEqual(inputShape);
    expect(dx.shape).toEqual(inputShape);
    expect(dw.shape).toEqual(filterShape);
    expect(backend.readSync(y.dataId)).toEqual(new Float32Array([2, 4, 6, 8]));
    expect(backend.readSync(dx.dataId)).toEqual(new Float32Array([2, 4, 6, 8]));
    expect(backend.readSync(dw.dataId)).toEqual(new Float32Array([30]));
    [x, filter, dy, y, dx, dw].forEach(t => backend.disposeData(t.dataId));
    expect(backend.numDataIds()).toBe(0);
  });

  it('keeps separate depthwise channels and multipliers', () => {
    const backend = new MathBackendCPU();
    const inputShape: [number, number, number, number] = [1, 1, 2, 2];
    const x = backend.makeTensorInfo(inputShape, 'float32',
        new Float32Array([1, 2, 3, 4]));
    const filter = backend.makeTensorInfo([1, 1, 2, 2], 'float32',
        new Float32Array([2, 3, 4, 5]));
    const dy = backend.makeTensorInfo([1, 1, 2, 4], 'float32',
        new Float32Array([1, 2, 3, 4, 5, 6, 7, 8]));
    const attrs = {strides: 1, dilations: 1, pad: 'valid' as const};
    const y = depthwiseConv2dNative({inputs: {x, filter}, backend,
      attrs: {...attrs, dataFormat: 'NHWC'}});
    const dx = dwConv2dInputGrad({inputs: {dy, filter},
      backend, attrs: {...attrs, inputShape}});
    expect(y.shape).toEqual(dy.shape);
    expect(backend.readSync(y.dataId)).toEqual(
        new Float32Array([2, 3, 8, 10, 6, 9, 16, 20]));
    expect(dx.shape).toEqual(inputShape);
    expect(backend.readSync(dx.dataId)).toEqual(
        new Float32Array([8, 32, 28, 68]));
    [x, filter, dy, y, dx].forEach(t => backend.disposeData(t.dataId));
    expect(backend.numDataIds()).toBe(0);
  });
});

describe('checked CPU ragged and sparse metadata', () => {
  it('retains scalar broadcast, descending ranges and empty rows', () => {
    const scalar = raggedRangeImpl(new Int32Array([0]), [], 'int32',
        new Int32Array([3]), [], new Int32Array([1]), []);
    expect(scalar).toEqual([new Int32Array([0, 3]), new Int32Array([0, 1, 2])]);
    const rows = raggedRangeImpl(new Int32Array([4, 1]), [2], 'int32',
        new Int32Array([0, 0]), [2], new Int32Array([-2, 1]), [2]);
    expect(rows).toEqual([new Int32Array([0, 2, 2]), new Int32Array([4, 2])]);
    expect(() => raggedRangeImpl(new Int32Array(0), [], 'int32',
        new Int32Array([3]), [], new Int32Array([1]), [])).toThrowError();
  });

  it('gathers ragged rows in requested order, including empty rows', () => {
    const output = raggedGatherImpl([new Int32Array([0, 2, 2, 3])], [[4]],
        new Int32Array([10, 20, 30]), [3], 'int32',
        new Int32Array([2, 0, 1]), [3], 1);
    expect(output).toEqual([[new Int32Array([0, 1, 3, 3])],
      new Int32Array([30, 10, 20]), [3]]);
  });

  it('densifies an inferred shape while preserving empty rows and padding', () => {
    const output = raggedTensorToTensorImpl(new Int32Array([-1]), [],
        new Int32Array([1, 2, 3]), [3], 'int32', new Int32Array([0]), [],
        [new Int32Array([0, 2, 2, 3])], [[4]], ['ROW_SPLITS']);
    expect(output).toEqual([[3, 2], new Int32Array([1, 2, 0, 0, 3, 0])]);
  });

  it('infers dense trailing dimensions and checks explicit shape constraints', () => {
    const values = new Int32Array([1, 2, 3, 4, 5, 6]);
    const partitions = [new Int32Array([0, 2, 2, 3])];
    const densify = (shape: Int32Array, shapeShape: number[]) =>
        raggedTensorToTensorImpl(shape, shapeShape, values, [3, 2],
            'int32', new Int32Array([-9]), [], partitions, [[4]],
            ['ROW_SPLITS']);
    const expected = [[3, 2, 2],
      new Int32Array([1, 2, 3, 4, -9, -9, -9, -9, 5, 6, -9, -9])];
    expect(densify(new Int32Array([-1]), [])).toEqual(expected);
    expect(densify(new Int32Array([-1, -1, -1]), [3])).toEqual(expected);
    expect(densify(new Int32Array([3, 2, 2]), [3])).toEqual(expected);
    expect(() => densify(new Int32Array([3, 2, 4]), [3]))
        .toThrowError(/are incompatible/);
    expect(() => densify(new Int32Array([0]), []))
        .toThrowError(/only valid scalar shape tensor/);
    expect(() => densify(new Int32Array([3, 2]), [2]))
        .toThrowError(/are incompatible/);
  });

  it('fills sparse rows, restores row order and retains reverse indices', () => {
    const output = sparseFillEmptyRowsImpl(new Int32Array([2, 0, 0, 1]),
        [2, 2], 'int32', new Int32Array([5, 7]), 'int32',
        new Int32Array([3, 2]), -1);
    expect(output).toEqual([new Int32Array([0, 1, 1, 0, 2, 0]), [3, 2],
      new Int32Array([7, -1, 5]), [false, true, false], [2, 0]]);
  });
});

describe('checked CPU string and index kernels', () => {
  it('preserves empty string tokens, short sequences and ragged splits', () => {
    const a = new Uint8Array([97]);
    const b = new Uint8Array([98]);
    expect(stringNGramsImpl([a, b], new Int32Array([0, 2, 2]),
        ' ', [2], '', '', 0, true)).toEqual([
      [new Uint8Array([97, 32, 98])], new Int32Array([0, 1, 1])]);
    expect(stringSplitImpl([new Uint8Array([97, 44, 44, 98])],
        new Uint8Array([44]), false)).toEqual([
      new Int32Array([0, 0, 0, 1, 0, 2]), [a, new Uint8Array(0), b], [1, 3]]);
  });
  it('preserves inferred sparse dimensions, segment gaps and means', () => {
    expect(sparseReshapeImpl(new Int32Array([1, 2]), [1, 2], 'int32',
        [2, 3], [3, -1])).toEqual([new Int32Array([2, 1]), [1, 2], [3, 2]]);
    expect(sparseSegmentReductionImpl(new Float32Array([2, 4, 8]), [3, 1],
        'float32', new Int32Array([0, 1, 2]), new Int32Array([0, 0, 2]),
        true, -1)).toEqual([new Float32Array([3, -1, 8]), [3, 1]]);
  });
  it('preserves first-occurrence unique order and stable TopK ties', () => {
    const unique = uniqueImpl(new Int32Array([4, 2, 4]), 0, [3], 'int32');
    expect(unique).toEqual({outputValues: new Int32Array([4, 2]),
      outputShape: [2], indices: new Int32Array([0, 1, 0])});
    const [values, indices] = topKImpl(new Float32Array([4, 2, 4]),
        [3], 'float32', 2, true);
    expect(values.values).toEqual(new Float32Array([4, 4]));
    expect(indices.values).toEqual(new Int32Array([0, 2]));
  });
});


describe('checked CPU cumulative and image geometry', () => {
  it('preserves exclusive reverse accumulation and numeric identities', () => {
    const backend = new MathBackendCPU();
    const x = backend.makeTensorInfo([2, 3], 'float32',
        new Float32Array([1, 2, 3, 4, 0, 2]));
    const args = {inputs: {x}, backend, attrs: {axis: 1, reverse: true, exclusive: true}};
    const sum = cumsum(args);
    const product = cumprod(args);
    expect(backend.readSync(sum.dataId)).toEqual(new Float32Array([5, 3, 0, 2, 2, 0]));
    expect(backend.readSync(product.dataId)).toEqual(new Float32Array([6, 3, 1, 0, 2, 1]));
    [x, sum, product].forEach(t => backend.disposeData(t.dataId));
  });

  it('preserves reflected and symmetric edges, including zeros', () => {
    const backend = new MathBackendCPU();
    const x = backend.makeTensorInfo([3], 'float32', new Float32Array([0, 2, 4]));
    const paddings: Array<[number, number]> = [[1, 1]];
    const reflect = mirrorPad({inputs: {x}, backend, attrs: {paddings, mode: 'reflect'}});
    const symmetric = mirrorPad({inputs: {x}, backend, attrs: {paddings, mode: 'symmetric'}});
    expect(backend.readSync(reflect.dataId)).toEqual(new Float32Array([2, 0, 2, 4, 2]));
    expect(backend.readSync(symmetric.dataId)).toEqual(new Float32Array([0, 0, 2, 4, 4]));
    [x, reflect, symmetric].forEach(t => backend.disposeData(t.dataId));
  });

  it('maps NHWC depth and flips each row without changing channel order', () => {
    const backend = new MathBackendCPU();
    const x = backend.makeTensorInfo([1, 1, 1, 4], 'float32', new Float32Array([0, 1, 2, 3]));
    const expanded = depthToSpace({inputs: {x}, backend, attrs: {blockSize: 2, dataFormat: 'NHWC'}});
    expect(expanded.shape).toEqual([1, 2, 2, 1]);
    expect(backend.readSync(expanded.dataId)).toEqual(new Float32Array([0, 1, 2, 3]));
    const flipped = flipLeftRightConfig.kernelFunc({inputs: {image: expanded}, backend});
    if (Array.isArray(flipped)) {
      throw new Error('Expected one flipped image.');
    }
    expect(backend.readSync(flipped.dataId)).toEqual(new Float32Array([1, 0, 3, 2]));
    [x, expanded, flipped].forEach(t => backend.disposeData(t.dataId));
  });

  it('concatenates nonempty matrices by rows while ignoring empty inputs', () => {
    const backend = new MathBackendCPU();
    const a = backend.makeTensorInfo([2, 1], 'float32', new Float32Array([0, 2]));
    const b = backend.makeTensorInfo([2, 2], 'float32', new Float32Array([3, 4, 5, 6]));
    const empty = backend.makeTensorInfo([2, 0], 'float32', new Float32Array());
    const result = concat({inputs: [a, empty, b], backend, attrs: {axis: -1}});
    expect(result.shape).toEqual([2, 3]);
    expect(backend.readSync(result.dataId)).toEqual(new Float32Array([0, 3, 4, 2, 5, 6]));
    [a, b, empty, result].forEach(t => backend.disposeData(t.dataId));
  });
});

describe('checked CPU kernel reads', () => {
  it('transposes, splits and unpacks zero-valued entries in order', () => {
    const backend = new MathBackendCPU();
    const x = backend.makeTensorInfo([2, 3], 'float32',
        new Float32Array([0, 1, 2, 3, 4, 5]));
    const transposed = transpose({inputs: {x}, backend, attrs: {perm: [1, 0]}});
    expect(transposed.shape).toEqual([3, 2]);
    expect(backend.readSync(transposed.dataId)).toEqual(new Float32Array([0, 3, 1, 4, 2, 5]));
    const splits = splitV({inputs: {x}, backend, attrs: {axis: 1, numOrSizeSplits: [1, 2]}});
    expect(splits.map(t => t.shape)).toEqual([[2, 1], [2, 2]]);
    expect(splits.map(t => backend.readSync(t.dataId))).toEqual([
      new Float32Array([0, 3]), new Float32Array([1, 2, 4, 5])]);
    const slices = unpack({inputs: {value: x}, backend, attrs: {axis: -1}});
    expect(slices.map(t => backend.readSync(t.dataId))).toEqual([
      new Float32Array([0, 3]), new Float32Array([1, 4]), new Float32Array([2, 5])]);
    [x, transposed, ...splits, ...slices].forEach(t => backend.disposeData(t.dataId));
  });

  it('preserves zero, negative and NaN activation values', () => {
    const backend = new MathBackendCPU();
    const x = backend.makeTensorInfo([4], 'float32', new Float32Array([0, -2, NaN, 3]));
    const result = leakyRelu({inputs: {x}, backend, attrs: {alpha: 0.5}});
    expect(backend.readSync(result.dataId)).toEqual(new Float32Array([0, -1, NaN, 3]));
    backend.disposeData(x.dataId);
    backend.disposeData(result.dataId);
  });

  it('samples the only available event without a CDF entry', () => {
    const backend = new MathBackendCPU();
    const logits = backend.makeTensorInfo([2, 1], 'float32', new Float32Array([1, 1]));
    const result = multinomial({inputs: {logits}, backend,
      attrs: {numSamples: 3, seed: 42, normalized: true}});
    expect(result.shape).toEqual([2, 3]);
    expect(backend.readSync(result.dataId)).toEqual(new Int32Array(6));
    backend.disposeData(logits.dataId);
    backend.disposeData(result.dataId);
  });
});

describe('typed CPU reduction result paths', () => {
  it('retains reduction shape, values and input ownership with keepDims', () => {
    const backend = new MathBackendCPU();
    const x = backend.makeTensorInfo([2, 2], 'float32', new Float32Array([1, 2, 3, 4]));
    for (const keepDims of [false, true]) {
      const out = sum({inputs: {x}, backend, attrs: {axis: [1], keepDims}});
      expect(out.shape).toEqual(keepDims ? [2, 1] : [2]);
      expect(backend.readSync(out.dataId)).toEqual(new Float32Array([3, 7]));
      backend.disposeData(out.dataId);
    }
    expect(backend.refCount(x.dataId)).toBe(1);
    backend.disposeData(x.dataId);
    expect(backend.numDataIds()).toBe(0);
  });
});

describe('shared CPU dilation maximum and gradient dispatch', () => {
  const cases = [
    {
      name: 'retains the first tied maximum',
      inputShape: [1, 2, 2, 1], input: [2, 2, 1, 0],
      filterShape: [2, 2, 1], filter: [0, 0, 0, 0],
      outputShape: [1, 1, 1, 1], dy: [3], pad: 'valid',
      output: [2], dx: [3, 0, 0, 0], df: [3, 0, 0, 0]
    },
    {
      name: 'accumulates repeated maxima with asymmetric padding',
      inputShape: [1, 1, 3, 1], input: [1, 3, 2],
      filterShape: [1, 2, 1], filter: [0, 0],
      outputShape: [1, 1, 3, 1], dy: [1, 2, 3], pad: 'same',
      output: [3, 3, 2], dx: [0, 3, 3], df: [5, 1]
    },
    {
      name: 'keeps batch and channel gradient coordinates independent',
      inputShape: [2, 1, 2, 2], input: [1, 5, 3, 2, 4, 0, 2, 6],
      filterShape: [1, 2, 2], filter: [0, 0, 0, 0],
      outputShape: [2, 1, 1, 2], dy: [2, 3, 4, 5], pad: 'valid',
      output: [3, 5, 4, 6], dx: [0, 3, 2, 0, 4, 0, 0, 5],
      df: [4, 3, 2, 5]
    }
  ];
  for (const testCase of cases) {
    it(testCase.name, () => {
      const backend = new MathBackendCPU();
      const x = backend.makeTensorInfo(testCase.inputShape, 'float32',
          new Float32Array(testCase.input));
      const filter = backend.makeTensorInfo(testCase.filterShape, 'float32',
          new Float32Array(testCase.filter));
      const dy = backend.makeTensorInfo(testCase.outputShape, 'float32',
          new Float32Array(testCase.dy));
      const attrs = {strides: 1, pad: testCase.pad, dilations: 1};
      const forward = dilation2DConfig.kernelFunc({inputs: {x, filter}, backend, attrs});
      const inputs = {x, filter, dy: {...dy, rank: 4}};
      const dx = dilation2DBackpropInputConfig.kernelFunc({inputs, backend, attrs});
      const df = dilation2DBackpropFilterConfig.kernelFunc({inputs, backend, attrs});
      if (Array.isArray(forward) || Array.isArray(dx) || Array.isArray(df)) {
        throw new Error('Dilation kernels must return a single tensor.');
      }
      expect(forward.shape).toEqual(testCase.outputShape);
      expect(dx.shape).toEqual(x.shape);
      expect(df.shape).toEqual(filter.shape);
      expect(backend.readSync(forward.dataId)).toEqual(new Float32Array(testCase.output));
      expect(backend.readSync(dx.dataId)).toEqual(new Float32Array(testCase.dx));
      expect(backend.readSync(df.dataId)).toEqual(new Float32Array(testCase.df));
      [x, filter, dy, forward, dx, df].forEach(t => backend.disposeData(t.dataId));
      expect(backend.numDataIds()).toBe(0);
    });
  }
});

describe('CPU reduction and checked numeric traversal', () => {
  it('preserves transposed boolean reductions, retained axes and ownership', () => {
    const backend = new MathBackendCPU();
    const x = backend.makeTensorInfo([2, 2], 'bool', new Uint8Array([1, 0, 1, 1]));
    const args = {inputs: {x}, backend, attrs: {axis: [0], keepDims: true}};
    const a = all(args);
    const b = anyReduction(args);
    expect(a.shape).toEqual([1, 2]);
    expect(b.shape).toEqual([1, 2]);
    expect(backend.readSync(a.dataId)).toEqual(new Uint8Array([1, 0]));
    expect(backend.readSync(b.dataId)).toEqual(new Uint8Array([1, 1]));
    [a, b, x].forEach(tensor => backend.disposeData(tensor.dataId));
    expect(backend.numDataIds()).toBe(0);
  });

  it('propagates NaN and retains the first signed zero in min and max', () => {
    const backend = new MathBackendCPU();
    const x = backend.makeTensorInfo([2, 3], 'float32',
        new Float32Array([3, NaN, 1, -0, 0, -0]));
    const a = min({inputs: {x}, backend, attrs: {axis: [1], keepDims: false}});
    const b = max({inputs: {x}, backend, attrs: {reductionIndices: [1], keepDims: false}});
    expect(backend.readSync(a.dataId)).toEqual(new Float32Array([NaN, -0]));
    expect(backend.readSync(b.dataId)).toEqual(new Float32Array([NaN, -0]));
    [a, b, x].forEach(tensor => backend.disposeData(tensor.dataId));
    expect(backend.numDataIds()).toBe(0);
  });

  it('preserves historical empty-block conversions', () => {
    const backend = new MathBackendCPU();
    const x = backend.makeTensorInfo([2, 0], 'bool', new Uint8Array(0));
    const y = backend.makeTensorInfo([2, 0], 'float32', new Float32Array(0));
    const args = {inputs: {x}, backend, attrs: {axis: [1], keepDims: false}};
    const a = all(args);
    const b = anyReduction(args);
    const c = min({inputs: {x: y}, backend, attrs: {axis: [1], keepDims: false}});
    const d = max({inputs: {x: y}, backend, attrs: {reductionIndices: [1], keepDims: false}});
    expect(backend.readSync(a.dataId)).toEqual(new Uint8Array([0, 0]));
    expect(backend.readSync(b.dataId)).toEqual(new Uint8Array([0, 0]));
    expect(backend.readSync(c.dataId)).toEqual(new Float32Array([NaN, NaN]));
    expect(backend.readSync(d.dataId)).toEqual(new Float32Array([NaN, NaN]));
    [a, b, c, d, x, y].forEach(tensor => backend.disposeData(tensor.dataId));
    expect(backend.numDataIds()).toBe(0);
  });

  it('retains batch normalisation defaults and cyclic parameter indexing', () => {
    const backend = new MathBackendCPU();
    const x = backend.makeTensorInfo([2, 2], 'float32', new Float32Array([1, 2, 3, 4]));
    const mean = backend.makeTensorInfo([2], 'float32', new Float32Array([1, 2]));
    const variance = backend.makeTensorInfo([2], 'float32', new Float32Array([1, 4]));
    const scale = backend.makeTensorInfo([2], 'float32', new Float32Array([2, 4]));
    const offset = backend.makeTensorInfo([2], 'float32', new Float32Array([1, 2]));
    const attrs = {varianceEpsilon: 0};
    const a = batchNorm({inputs: {x, mean, variance, scale: null, offset: null}, backend, attrs});
    const b = batchNorm({inputs: {x, mean, variance, scale, offset}, backend, attrs});
    expect(backend.readSync(a.dataId)).toEqual(new Float32Array([0, 0, 2, 1]));
    expect(backend.readSync(b.dataId)).toEqual(new Float32Array([1, 2, 5, 6]));
    [a, b, x, mean, variance, scale, offset].forEach(tensor => backend.disposeData(tensor.dataId));
    expect(backend.numDataIds()).toBe(0);
  });

  it('selects only the chosen values and retains zero', () => {
    const backend = new MathBackendCPU();
    const condition = backend.makeTensorInfo([3], 'bool', new Uint8Array([1, 0, 1]));
    const t = backend.makeTensorInfo([3], 'float32', new Float32Array([0, NaN, 3]));
    const e = backend.makeTensorInfo([3], 'float32', new Float32Array([NaN, 2, NaN]));
    const result = select({inputs: {condition, t, e}, backend});
    expect(backend.readSync(result.dataId)).toEqual(new Float32Array([0, 2, 3]));
    [condition, t, e, result].forEach(tensor => backend.disposeData(tensor.dataId));
    expect(backend.numDataIds()).toBe(0);
  });

  it('checks concatenation storage without changing interleaving', () => {
    const inputs = [
      {vals: new Float32Array([0, 2]), shape: [2, 1]},
      {vals: new Float32Array([1, 3]), shape: [2, 1]}
    ];
    expect(concatImpl(inputs, [2, 2], 'float32', false))
        .toEqual(new Float32Array([0, 1, 2, 3]));
    expect(() => concatImpl([{vals: new Float32Array(0), shape: [1, 1]}],
        [1, 1], 'float32', false)).toThrowError();
  });

  it('preserves binary broadcasting, string payloads and empty output', () => {
    const subtract = createSimpleBinaryKernelImpl((a, b) => Number(a) - Number(b));
    expect(subtract([2, 1], [1, 2], new Float32Array([0, 3]),
        new Float32Array([1, 2]), 'float32'))
        .toEqual([new Float32Array([-1, -2, 2, 1]), [2, 2]]);
    expect(subtract([2], [1], ['', '2'], ['1'], 'float32'))
        .toEqual([new Float32Array([-1, 1]), [2]]);
    expect(subtract([0], [1], new Float32Array(0), new Float32Array([1]), 'float32'))
        .toEqual([new Float32Array(0), [0]]);
  });
});

describe('CPU binary payload and complex broadcasting', () => {
  it('repeats complex scalar components across a leading dimension', () => {
    const [real, imag, shape] = addComplexImpl(
        [], [3], new Float32Array([2]), new Float32Array([-1]),
        new Float32Array([0, 1, 2]), new Float32Array([3, 4, 5]));
    expect(shape).toEqual([3]);
    expect(real).toEqual(new Float32Array([2, 3, 4]));
    expect(imag).toEqual(new Float32Array([2, 3, 4]));
  });

  it('retains non-leading broadcast dimensions and empty output', () => {
    const [real, imag, shape] = addComplexImpl(
        [2, 1], [1, 2], new Float32Array([0, 3]),
        new Float32Array([1, 2]), new Float32Array([4, 5]),
        new Float32Array([6, 7]));
    expect(shape).toEqual([2, 2]);
    expect(real).toEqual(new Float32Array([4, 5, 7, 8]));
    expect(imag).toEqual(new Float32Array([7, 8, 8, 9]));
    expect(addComplexImpl([0], [1], new Float32Array(0),
        new Float32Array(0), new Float32Array([1]),
        new Float32Array([2]))).toEqual(
        [new Float32Array(0), new Float32Array(0), [0]]);
  });

  it('retains numeric and UTF-8 string equality semantics', () => {
    const backend = new MathBackendCPU();
    const a = backend.makeTensorInfo([2], 'string', ['é', '']);
    const b = backend.makeTensorInfo([2], 'string', ['é', 'x']);
    const c = backend.makeTensorInfo([2], 'float32', new Float32Array([0, 2]));
    const d = backend.makeTensorInfo([2], 'float32', new Float32Array([0, 3]));
    const strings = equal({inputs: {a, b}, backend});
    const numbers = equal({inputs: {a: c, b: d}, backend});
    if (Array.isArray(strings) || Array.isArray(numbers)) {
      throw new Error('Equality must return one tensor.');
    }
    expect(backend.readSync(strings.dataId)).toEqual(new Uint8Array([1, 0]));
    expect(backend.readSync(numbers.dataId)).toEqual(new Uint8Array([1, 0]));
    [a, b, c, d, strings, numbers].forEach(t => backend.disposeData(t.dataId));
    expect(backend.numDataIds()).toBe(0);
  });
});

describe('checked CPU insertion points and numeric kernel entries', () => {
  it('retains left and right insertion points for duplicate and NaN queries', () => {
    const sorted = new Float32Array([0, 2, 2, 4, -1, 0, 0, 3]);
    const queries = new Float32Array([2, 5, NaN, 0, -2, NaN]);
    expect(searchSortedImpl(sorted, queries, 2, 4, 3, 'left'))
        .toEqual(new Int32Array([1, 4, 0, 1, 0, 0]));
    expect(searchSortedImpl(sorted, queries, 2, 4, 3, 'right'))
        .toEqual(new Int32Array([3, 4, 0, 3, 0, 0]));
    expect(searchSortedImpl(new Float32Array(0), new Float32Array([3]), 1, 0, 1, 'right'))
        .toEqual(new Int32Array([0]));
  });
  it('retains ELU gradient branches and NaN without coercing zero', () => {
    const backend = new MathBackendCPU();
    const y = backend.makeTensorInfo([4], 'float32', new Float32Array([0, -0.5, 2, NaN]));
    const dy = backend.makeTensorInfo([4], 'float32', new Float32Array([0, 4, -2, 1]));
    const result = eluGrad({inputs: {y, dy}, backend});
    expect(backend.readSync(result.dataId)).toEqual(new Float32Array([0, 2, -2, NaN]));
    [y, dy, result].forEach(t => backend.disposeData(t.dataId));
    expect(backend.numDataIds()).toBe(0);
  });
  it('retains asymmetric padding, empty input and the fill value', () => {
    const backend = new MathBackendCPU();
    const x = backend.makeTensorInfo([2], 'float32', new Float32Array([0, -3]));
    const empty = backend.makeTensorInfo([0], 'float32', new Float32Array(0));
    const result = padV2({inputs: {x}, backend, attrs: {paddings: [[1, 2]], constantValue: 5}});
    const emptyResult = padV2({inputs: {x: empty}, backend, attrs: {paddings: [[1, 1]], constantValue: 7}});
    expect(result.shape).toEqual([5]);
    expect(backend.readSync(result.dataId)).toEqual(new Float32Array([5, 0, -3, 5, 5]));
    expect(emptyResult.shape).toEqual([2]);
    expect(backend.readSync(emptyResult.dataId)).toEqual(new Float32Array([7, 7]));
    [x, empty, result, emptyResult].forEach(t => backend.disposeData(t.dataId));
    expect(backend.numDataIds()).toBe(0);
  });
});


describe('checked CPU arithmetic and sequence entries', () => {
  it('preserves zero, NaN and empty absolute-value inputs', () => {
    expect(simpleAbsImpl(new Float32Array([0, -2, NaN])))
        .toEqual(new Float32Array([0, 2, NaN]));
    expect(simpleAbsImpl(new Float32Array(0))).toEqual(new Float32Array(0));
  });
  it('preserves product identity and rejects missing required values', () => {
    expect(prodImpl([2, 2], 'float32', new Float32Array([0, 2, -3, 4]), [1]).outVals)
        .toEqual(new Float32Array([0, -12]));
    expect(prodImpl([2, 0], 'float32', new Float32Array(0), [1]).outVals)
        .toEqual(new Float32Array([1, 1]));
    expect(() => prodImpl([2], 'float32', new Float32Array([1]), [0])).toThrowError();
  });
  it('retains step accumulation and empty or singleton sequences', () => {
    expect(linSpaceImpl(0, 2, 3)).toEqual(new Float32Array([0, 1, 2]));
    expect(linSpaceImpl(3, 5, 1)).toEqual(new Float32Array([3]));
    expect(rangeImpl(3, 0, 1, 'int32')).toEqual(new Int32Array([3, 2, 1]));
    expect(rangeImpl(0, 0, 1, 'int32')).toEqual(new Int32Array(0));
  });
});


describe('checked unary entries and regex attributes', () => {
  it('preserves zero, negative values, NaN and empty payloads', () => {
    const twice = createSimpleUnaryImpl((x: number) => x * 2);
    expect(twice(new Float32Array([0, -2, NaN]), 'float32'))
        .toEqual(new Float32Array([0, -4, NaN]));
    expect(twice(new Float32Array(0), 'float32'))
        .toEqual(new Float32Array(0));
    expect(() => twice(new Array<number>(1), 'float32'))
        .toThrowError(/Missing CPU metadata entry/);
  });

  it('retains empty strings and distinguishes global and first replacement', () => {
    const values = ['', 'aba', 'aa'];
    expect(staticRegexReplaceImpl(values, 'string',
        {pattern: 'a', rewrite: 'x', replaceGlobal: true}))
        .toEqual(['', 'xbx', 'xx']);
    expect(staticRegexReplaceImpl(values, 'string',
        {pattern: 'a', rewrite: 'x', replaceGlobal: false}))
        .toEqual(['', 'xba', 'xa']);
  });
});

describe('checked index kernels', () => {
  it('preserves weighted and unweighted bincounts and rejects missing weights', () => {
    const x = new Int32Array([0, 1, 0, 4]);
    expect(bincountImpl(x, new Float32Array([0, 2, 3, 4]),
        'float32', [4], 2)).toEqual(new Float32Array([3, 2]));
    expect(bincountImpl(x, new Float32Array(0), 'float32', [0], 2))
        .toEqual(new Float32Array([2, 1]));
    expect(() => bincountImpl(x, new Float32Array([1]),
        'float32', [4], 2)).toThrowError();
  });
  it('keeps off values for indices outside the one-hot depth', () => {
    const backend = new MathBackendCPU();
    const indices = backend.makeTensorInfo([4], 'int32',
        new Int32Array([0, 1, -1, 2]));
    const result = oneHot({inputs: {indices}, backend,
      attrs: {depth: 2, dtype: 'float32', onValue: 5, offValue: -1}});
    expect(result.shape).toEqual([4, 2]);
    expect(backend.readSync(result.dataId))
        .toEqual(new Float32Array([5, -1, -1, 5, -1, -1, -1, -1]));
    [indices, result].forEach(t => backend.disposeData(t.dataId));
    expect(backend.numDataIds()).toBe(0);
  });
});

describe('CPU resize gradient batch offsets', () => {
  it('uses independent upstream strides for each resized batch', () => {
    const backend = new MathBackendCPU();
    const images = backend.makeTensorInfo([2, 1, 2, 1], 'float32',
        new Float32Array([1, 2, 3, 4]));
    const dy = backend.makeTensorInfo([2, 1, 4, 1], 'float32',
        new Float32Array([1, 2, 3, 4, 10, 20, 30, 40]));
    const size: [number, number] = [1, 4];
    const attrs = {size, alignCorners: false, halfPixelCenters: false};
    const dx = resizeNearestNeighborGrad({inputs: {images, dy}, backend, attrs});
    expect(dx.shape).toEqual(images.shape);
    expect(backend.readSync(dx.dataId)).toEqual(
        new Float32Array([3, 7, 30, 70]));
    [images, dy, dx].forEach(t => backend.disposeData(t.dataId));
    expect(backend.numDataIds()).toBe(0);
  });
  it('keeps NaN gradients and accumulates repeated bilinear contributions', () => {
    const backend = new MathBackendCPU();
    const images = backend.makeTensorInfo([1, 1, 1, 1], 'float32',
        new Float32Array([0]));
    const dy = backend.makeTensorInfo([1, 2, 2, 1], 'float32',
        new Float32Array([1, 2, 3, 4]));
    const size: [number, number] = [2, 2];
    const attrs = {size, alignCorners: true, halfPixelCenters: false};
    const dx = resizeBilinearGrad({inputs: {images, dy}, backend, attrs});
    expect(backend.readSync(dx.dataId)).toEqual(new Float32Array([10]));
    const nanDy = backend.makeTensorInfo([1, 2, 2, 1], 'float32',
        new Float32Array([NaN, 2, 3, 4]));
    const nanDx = resizeBilinearGrad({
      inputs: {images, dy: nanDy}, backend, attrs
    });
    expect(backend.readSync(nanDx.dataId)).toEqual(new Float32Array([NaN]));
    [images, dy, dx, nanDy, nanDx].forEach(t => backend.disposeData(t.dataId));
    expect(backend.numDataIds()).toBe(0);
  });
});

describe('CPU resize empty input behaviour', () => {
  it('keeps NaN for non-empty outputs of an empty spatial dimension', () => {
    const backend = new MathBackendCPU();
    const images = backend.makeTensorInfo([1, 0, 2, 1], 'float32',
        new Float32Array(0));
    const size: [number, number] = [1, 2];
    const attrs = {size, alignCorners: false, halfPixelCenters: false};
    const args = {inputs: {images}, backend, attrs};
    const bilinear = resizeBilinear(args);
    const nearest = resizeNearestNeighbor(args);
    expect(bilinear.shape).toEqual([1, 1, 2, 1]);
    expect(nearest.shape).toEqual(bilinear.shape);
    expect(backend.readSync(bilinear.dataId)).toEqual(
        new Float32Array([NaN, NaN]));
    expect(backend.readSync(nearest.dataId)).toEqual(
        new Float32Array([NaN, NaN]));
    [images, bilinear, nearest].forEach(t => backend.disposeData(t.dataId));
    expect(backend.numDataIds()).toBe(0);
  });
});

describe('CPU multidimensional matrix batches and required tensor entries', () => {
  it('broadcasts independent singleton batch axes in row-major order', () => {
    const backend = new MathBackendCPU();
    const a = backend.makeTensorInfo([2, 1, 1, 1], 'float32',
        new Float32Array([2, 3]));
    const b = backend.makeTensorInfo([1, 3, 1, 1], 'float32',
        new Float32Array([5, 7, 11]));
    const result = batchMatMul({inputs: {a, b}, backend,
      attrs: {transposeA: false, transposeB: false}});
    expect(result.shape).toEqual([2, 3, 1, 1]);
    expect(backend.readSync(result.dataId)).toEqual(
        new Float32Array([10, 14, 22, 15, 21, 33]));
    [a, b, result].forEach(t => backend.disposeData(t.dataId));
    expect(backend.numDataIds()).toBe(0);
  });

  it('retains a zero broadcast batch dimension', () => {
    const backend = new MathBackendCPU();
    const a = backend.makeTensorInfo([0, 1, 1], 'float32',
        new Float32Array(0));
    const b = backend.makeTensorInfo([1, 1, 1], 'float32',
        new Float32Array([5]));
    const result = batchMatMul({inputs: {a, b}, backend,
      attrs: {transposeA: false, transposeB: false}});
    expect(result.shape).toEqual([0, 1, 1]);
    expect(backend.readSync(result.dataId)).toEqual(new Float32Array(0));
    [a, b, result].forEach(t => backend.disposeData(t.dataId));
    expect(backend.numDataIds()).toBe(0);
  });

  it('accumulates duplicate scatter indices and preserves NaN', () => {
    const backend = new MathBackendCPU();
    const indices = backend.makeTensorInfo([3, 1], 'int32',
        new Int32Array([0, 0, 2]));
    const updates = backend.makeTensorInfo([3], 'float32',
        new Float32Array([0, 2, NaN]));
    const result = scatterNd({inputs: {indices, updates}, backend,
      attrs: {shape: [3]}});
    expect(backend.readSync(result.dataId)).toEqual(
        new Float32Array([2, 0, NaN]));
    [indices, updates, result].forEach(t => backend.disposeData(t.dataId));
    expect(backend.numDataIds()).toBe(0);
  });

  it('broadcasts a scalar sparse update without replacing zero by the default', () => {
    const backend = new MathBackendCPU();
    const sparseIndices = backend.makeTensorInfo([2, 1], 'int32',
        new Int32Array([0, 2]));
    const sparseValues = backend.makeTensorInfo([], 'float32',
        new Float32Array([0]));
    const defaultValue = backend.makeTensorInfo([], 'float32',
        new Float32Array([5]));
    const result = sparseToDense({inputs: {sparseIndices, sparseValues, defaultValue},
      backend, attrs: {outputShape: [3]}});
    expect(backend.readSync(result.dataId)).toEqual(new Float32Array([0, 5, 0]));
    [sparseIndices, sparseValues, defaultValue, result].forEach(
        t => backend.disposeData(t.dataId));
    expect(backend.numDataIds()).toBe(0);
  });

  it('retains empty string and zero payloads in tile and gather', () => {
    const strings = buffer([2], 'string', ['', 'x']);
    expect(tileImpl(strings, [2]).values).toEqual(['', 'x', '', 'x']);
    const x = buffer([1, 1, 2, 1], 'int32', new Int32Array([0, 4]));
    const indices = buffer([1, 2], 'int32', new Int32Array([1, 0]));
    expect(gatherV2Impl(x, indices, [1, 1, 2, 1]).values)
        .toEqual(new Int32Array([4, 0]));
  });
});

describe('checked CPU and shared native storage adapters', () => {
  it('preserves zero, NaN and empty encoded scalars and rejects missing storage', () => {
    expect(backend_util.numericStorageScalar(new Float32Array([0]))).toBe(0);
    expect(backend_util.numericStorageScalar(new Float32Array([NaN]))).toBeNaN();
    expect(backend_util.encodedStringStorageScalar([new Uint8Array(0)]))
        .toEqual(new Uint8Array(0));
    expect(() => backend_util.numericStorageScalar(new Float32Array(0))).toThrowError();
    expect(() => backend_util.numericStorageScalar([new Uint8Array(0)])).toThrowError();
    expect(() => backend_util.encodedStringStorageScalar([])).toThrowError();
    expect(() => backend_util.encodedStringStorageScalar(new Uint8Array([1]))).toThrowError();
  });

  it('preserves int32 and bool sparse defaults and encoded string updates', () => {
    const backend = new MathBackendCPU();
    const sparseIndices = backend.makeTensorInfo([1, 1], 'int32', new Int32Array([1]));
    const intValues = backend.makeTensorInfo([], 'int32', new Int32Array([7]));
    const intDefault = backend.makeTensorInfo([], 'int32', new Int32Array([0]));
    const boolValues = backend.makeTensorInfo([], 'bool', new Uint8Array([0]));
    const boolDefault = backend.makeTensorInfo([], 'bool', new Uint8Array([1]));
    const stringValues = backend.makeTensorInfo([], 'string', ['x']);
    const stringDefault = backend.makeTensorInfo([], 'string', ['']);
    const run = (sparseValues: typeof intValues, defaultValue: typeof intDefault) =>
        sparseToDense({inputs: {sparseIndices, sparseValues, defaultValue},
          backend, attrs: {outputShape: [3]}});
    const intResult = run(intValues, intDefault);
    const boolResult = run(boolValues, boolDefault);
    const stringResult = run(stringValues, stringDefault);
    expect(backend.readSync(intResult.dataId)).toEqual(new Int32Array([0, 7, 0]));
    expect(backend.readSync(boolResult.dataId)).toEqual(new Uint8Array([1, 0, 1]));
    expect(backend.requireValues(stringResult.dataId)).toEqual([
      new Uint8Array(0), new Uint8Array([120]), new Uint8Array(0)
    ]);
    [sparseIndices, intValues, intDefault, boolValues, boolDefault, stringValues,
     stringDefault, intResult, boolResult, stringResult].forEach(t => backend.disposeData(t.dataId));
    expect(backend.numDataIds()).toBe(0);
  });

  it('runs the shared string split and sparse fill adapters with CPU storage', () => {
    const backend = new MathBackendCPU();
    const input = backend.makeTensorInfo([1], 'string', ['ab']);
    const delimiter = backend.makeTensorInfo([], 'string', ['']);
    const split = stringSplit({inputs: {input, delimiter}, backend, attrs: {skipEmpty: true}});
    const [splitIndices, splitValues, splitShape] = split;
    expect(backend.requireValues(splitIndices.dataId)).toEqual(new Int32Array([0, 0, 0, 1]));
    expect(backend.requireValues(splitValues.dataId)).toEqual([new Uint8Array([97]), new Uint8Array([98])]);
    expect(backend.requireValues(splitShape.dataId)).toEqual(new Int32Array([1, 2]));
    const indices = backend.makeTensorInfo([1, 2], 'int32', new Int32Array([1, 0]));
    const values = backend.makeTensorInfo([1], 'float32', new Float32Array([3]));
    const denseShape = backend.makeTensorInfo([2], 'int32', new Int32Array([2, 1]));
    const defaultValue = backend.makeTensorInfo([], 'float32', new Float32Array([0]));
    const filled = sparseFillEmptyRows({inputs: {indices, values, denseShape, defaultValue}, backend});
    const [filledIndices, filledValues, emptyRows, reverseMap] = filled;
    expect(backend.requireValues(filledIndices.dataId)).toEqual(new Int32Array([0, 0, 1, 0]));
    expect(backend.requireValues(filledValues.dataId)).toEqual(new Float32Array([0, 3]));
    expect(backend.requireValues(emptyRows.dataId)).toEqual(new Uint8Array([1, 0]));
    expect(backend.requireValues(reverseMap.dataId)).toEqual(new Int32Array([1]));
    [input, delimiter, ...split, indices, values, denseShape, defaultValue, ...filled]
        .forEach(t => backend.disposeData(t.dataId));
    expect(backend.numDataIds()).toBe(0);
  });

  it('preserves scalar negation conversions and rejects sparse hash inputs', () => {
    expect(negImpl(new Float32Array([2, -3, NaN]), [3], 'float32')[0])
        .toEqual(new Float32Array([-2, 3, NaN]));
    expect(negImpl(new Int32Array([2, -3]), [2], 'int32')[0])
        .toEqual(new Int32Array([-2, 3]));
    expect(negImpl(new Uint8Array([0, 1]), [2], 'bool')[0])
        .toEqual(new Uint8Array([0, 1]));
    expect(stringToHashBucketFastImpl([new Uint8Array(0)], 7).length).toBe(1);
    expect(() => stringToHashBucketFastImpl(new Array<Uint8Array>(1), 7)).toThrowError();
  });
});

describe('string split and sparse segment branch regressions', () => {
  it('preserves empty token policy for single and multiple delimiters', () => {
    const input = [new Uint8Array([44, 97, 44, 44, 98, 44])];
    for (const delimiter of [new Uint8Array([44]), new Uint8Array([44, 59])]) {
      const [indices, tokens, shape] = stringSplitImpl(input, delimiter, false);
      expect(Array.from(indices)).toEqual([0, 0, 0, 1, 0, 2, 0, 3, 0, 4]);
      expect(tokens.map(token => Array.from(token))).toEqual([[], [97], [], [98], []]);
      expect(shape).toEqual([1, 5]);
      const [nonemptyIndices, nonemptyTokens, nonemptyShape] =
          stringSplitImpl(input, delimiter, true);
      expect(Array.from(nonemptyIndices)).toEqual([0, 0, 0, 1]);
      expect(nonemptyTokens.map(token => Array.from(token))).toEqual([[97], [98]]);
      expect(nonemptyShape).toEqual([1, 2]);
    }
  });

  it('retains empty, repeated and gapped sparse segment behaviour', () => {
    const input = new Float32Array([2, 4, 8]);
    const [empty, emptyShape] = sparseSegmentReductionImpl(
        input, [3, 1], 'float32', new Int32Array(0), new Int32Array(0), false, 7);
    expect(Array.from(empty)).toEqual([]);
    expect(emptyShape).toEqual([0, 1]);
    const [values, shape] = sparseSegmentReductionImpl(
        input, [3, 1], 'float32', new Int32Array([0, 1, 2]),
        new Int32Array([0, 0, 2]), true, 7);
    expect(Array.from(values)).toEqual([3, 7, 8]);
    expect(shape).toEqual([3, 1]);
    expect(() => sparseSegmentReductionImpl(
        input, [3, 1], 'float32', new Int32Array([0, 1, 2]),
        new Int32Array([1, 0, 2]))).toThrowError();
  });
});

describe('CPU shared cumulative and sparse segment dispatch', () => {
  it('preserves reverse exclusive scans across a non-final axis', () => {
    const backend = new MathBackendCPU();
    const x = backend.makeTensorInfo([2, 3], 'float32',
        new Float32Array([2, 3, 4, 5, 6, 7]));
    const args = {inputs: {x}, backend,
      attrs: {axis: 0, exclusive: true, reverse: true}};
    const sum = cumsum(args);
    const product = cumprod(args);
    expect(sum.shape).toEqual([2, 3]);
    expect(product.shape).toEqual([2, 3]);
    expect(backend.readSync(sum.dataId))
        .toEqual(new Float32Array([5, 6, 7, 0, 0, 0]));
    expect(backend.readSync(product.dataId))
        .toEqual(new Float32Array([5, 6, 7, 1, 1, 1]));
    [x, sum, product].forEach(t => backend.disposeData(t.dataId));
    expect(backend.numDataIds()).toBe(0);
  });

  it('keeps sparse mean distinct from sum and checks index shape', () => {
    const backend = new MathBackendCPU();
    const data = backend.makeTensorInfo([3, 1], 'float32',
        new Float32Array([2, 4, 8]));
    const indices = backend.makeTensorInfo([3], 'int32',
        new Int32Array([0, 1, 2]));
    const segmentIds = backend.makeTensorInfo([3], 'int32',
        new Int32Array([0, 0, 2]));
    const args = {inputs: {data, indices, segmentIds}, backend};
    const sum = sparseSegmentSum(args);
    const mean = sparseSegmentMean(args);
    expect(sum.shape).toEqual([3, 1]);
    expect(mean.shape).toEqual([3, 1]);
    expect(backend.readSync(sum.dataId)).toEqual(new Float32Array([6, 0, 8]));
    expect(backend.readSync(mean.dataId)).toEqual(new Float32Array([3, 0, 8]));
    const wrongIndices = backend.makeTensorInfo([1, 3], 'int32',
        new Int32Array([0, 1, 2]));
    const badArgs = {inputs: {data, indices: wrongIndices, segmentIds}, backend};
    expect(() => sparseSegmentSum(badArgs)).toThrowError(
        'Indices should be a vector but received shape\n         1,3');
    expect(() => sparseSegmentMean(badArgs)).toThrowError(
        'Indices should be a vector but received shape\n          1,3');
    [data, indices, segmentIds, sum, mean, wrongIndices].forEach(
        t => backend.disposeData(t.dataId));
    expect(backend.numDataIds()).toBe(0);
  });
});

describe('CPU bounds and ragged validation regressions', () => {
  it('retains the fixed pooling pair and batch-relative index convention', () => {
    const shape: [number, number, number, number] = [2, 2, 2, 1];
    const values = new Float32Array([1, 4, 2, 3, 8, 5, 7, 6]);
    const info = backend_util.computePool2DInfo(shape, 2, 2, [1, 1], 'valid');
    expect(maxPoolWithArgmaxImpl(values, shape, 'float32', false, info))
        .toEqual([new Float32Array([4, 8]), new Int32Array([1, 0])]);
    expect(maxPoolWithArgmaxImpl(values, shape, 'float32', true, info))
        .toEqual([new Float32Array([4, 8]), new Int32Array([1, 4])]);
  });

  it('skips the explicit first-dimension partition when indexing row IDs', () => {
    const values = new Int32Array([1, 2, 3]);
    const output = raggedTensorToTensorImpl(new Int32Array([-1]), [],
        values, [3], 'int32', new Int32Array([0]), [],
        [new Int32Array([3]), new Int32Array([0, 0, 2])], [[], [3]],
        ['FIRST_DIM_SIZE', 'VALUE_ROWIDS']);
    expect(output).toEqual([[3, 2], new Int32Array([1, 2, 0, 0, 3, 0])]);
  });
  it('retains gather defaults for negative and oversized indices', () => {
    const x = buffer([1, 1, 2, 1], 'int32', new Int32Array([0, 4]));
    const indices = buffer([1, 4], 'int32', new Int32Array([-1, 1, 2, 0]));
    expect(gatherV2Impl(x, indices, [1, 1, 4, 1]).values)
        .toEqual(new Int32Array([0, 4, 0, 0]));
  });

  it('retains the first, intermediate and final split validation errors', () => {
    const data = [new Uint8Array([97]), new Uint8Array([98])];
    const run = (splits: number[]) => stringNGramsImpl(
        data, new Int32Array(splits), ' ', [2], '', '', 0, true);
    expect(() => run([1, 2])).toThrowError('First split value must be 0, got 1');
    expect(() => run([0, 3, 2]))
        .toThrowError('Invalid split value 3, must be in [0, 2]');
    expect(() => run([0, 1]))
        .toThrowError('Last split value must be data size. Expected 2, got 1');
    expect(run([])).toEqual([new Array<Uint8Array>(2), new Int32Array(0)]);
  });
});

describe('CPU crop and resize sampling', () => {
  it('preserves interpolation and extrapolation for both sampling methods', () => {
    const backend = new MathBackendCPU();
    const image = backend.makeTensorInfo([1, 2, 2, 1], 'float32',
        new Float32Array([1, 2, 3, 4]));
    const boxes = backend.makeTensorInfo([2, 4], 'float32',
        new Float32Array([0, 0, 1, 1, -1, -1, 0, 0]));
    const boxInd = backend.makeTensorInfo([2], 'int32', new Int32Array([0, 0]));
    const bilinear = cropAndResize({inputs: {image, boxes, boxInd}, backend,
      attrs: {cropSize: [3, 3], method: 'bilinear', extrapolationValue: -7}});
    const nearest = cropAndResize({inputs: {image, boxes, boxInd}, backend,
      attrs: {cropSize: [3, 3], method: 'nearest', extrapolationValue: -7}});
    expect(backend.readSync(bilinear.dataId)).toEqual(new Float32Array([
      1, 1.5, 2, 2, 2.5, 3, 3, 3.5, 4, -7, -7, -7, -7, -7, -7, -7, -7, 1
    ]));
    expect(backend.readSync(nearest.dataId)).toEqual(new Float32Array([
      1, 2, 2, 3, 4, 4, 3, 4, 4, -7, -7, -7, -7, -7, -7, -7, -7, 1
    ]));
    [image, boxes, boxInd, bilinear, nearest].forEach(t => backend.disposeData(t.dataId));
    expect(backend.numDataIds()).toBe(0);
  });
});

describe('CPU fused convolution channel alignment', () => {
  it('aligns NCHW channel vectors for both bias and PReLU', () => {
    const backend = new MathBackendCPU();
    const x = backend.makeTensorInfo([1, 2, 1, 1], 'float32', new Float32Array([-2, 3]));
    const filter = backend.makeTensorInfo([1, 1, 2, 2], 'float32',
        new Float32Array([1, 0, 0, 1]));
    const bias = backend.makeTensorInfo([2], 'float32', new Float32Array([1, 2]));
    const preluActivationWeights = backend.makeTensorInfo(
        [2], 'float32', new Float32Array([0.5, 0.25]));
    const output = fusedConv2D({
      inputs: {x, filter, bias, preluActivationWeights}, backend,
      attrs: {strides: 1, pad: 0, dataFormat: 'NCHW', dilations: 1,
        dimRoundingMode: 'floor', activation: 'prelu'}
    });
    expect(output.shape).toEqual([1, 2, 1, 1]);
    expect(backend.readSync(output.dataId)).toEqual(new Float32Array([-0.5, 5]));
    [x, filter, bias, preluActivationWeights, output].forEach(
        t => backend.disposeData(t.dataId));
    expect(backend.numDataIds()).toBe(0);
  });
});


describe('CPU gatherND shape metadata', () => {
  it('gathers rows in index order after validating their trailing dimension', () => {
    const backend = new MathBackendCPU();
    const params = backend.makeTensorInfo([2, 2], 'float32', new Float32Array([1, 2, 3, 4]));
    const indices = backend.makeTensorInfo([2, 1], 'int32', new Int32Array([1, 0]));
    const out = gatherNd({inputs: {params, indices}, backend});
    expect(out.shape).toEqual([2, 2]);
    expect(backend.readSync(out.dataId)).toEqual(new Float32Array([3, 4, 1, 2]));
    const scalarIndex = backend.makeTensorInfo([], 'int32', new Int32Array([0]));
    expect(() => gatherNd({inputs: {params, indices: scalarIndex}, backend}))
        .toThrowError(/indices to be rank 1 or higher/);
    [params, indices, scalarIndex, out].forEach(t => backend.disposeData(t.dataId));
    expect(backend.numDataIds()).toBe(0);
  });
});


describe('CPU extremum reduction normalised axes', () => {
  it('preserves negative axis order and first ties', () => {
    const backend = new MathBackendCPU();
    const x = backend.makeTensorInfo([2, 3], 'float32',
        new Float32Array([0, -1, -1, 4, 4, 2]));
    const args = {inputs: {x}, backend, attrs: {axis: -1}};
    const minimum = argMin(args);
    const maximum = argMax(args);
    expect(backend.readSync(minimum.dataId)).toEqual(new Int32Array([1, 2]));
    expect(backend.readSync(maximum.dataId)).toEqual(new Int32Array([0, 0]));
    [x, minimum, maximum].forEach(t => backend.disposeData(t.dataId));
    expect(backend.numDataIds()).toBe(0);
  });
});


describe('CPU batch normalisation optional operands', () => {
  it('uses identical defaults for undefined and null operands', () => {
    const backend = new MathBackendCPU();
    const x = backend.makeTensorInfo([2], 'float32', new Float32Array([3, 5]));
    const mean = backend.makeTensorInfo([2], 'float32', new Float32Array([1, 1]));
    const variance = backend.makeTensorInfo([2], 'float32', new Float32Array([4, 4]));
    const scale = backend.makeTensorInfo([2], 'float32', new Float32Array([0, 2]));
    const offset = backend.makeTensorInfo([2], 'float32', new Float32Array([3, -1]));
    const attrs = {varianceEpsilon: 0};
    const omitted = batchNorm({
      // CG305: This fixture explicitly supplies undefined for both optional operands, distinct from the separate null and supplied cases.
      //@cg-expect-error
      inputs: {x, mean, variance, scale: undefined, offset: undefined},
      backend, attrs
    });
    const absent = batchNorm({inputs: {x, mean, variance, scale: null, offset: null}, backend, attrs});
    const supplied = batchNorm({inputs: {x, mean, variance, scale, offset}, backend, attrs});
    expect(backend.readSync(omitted.dataId)).toEqual(new Float32Array([1, 2]));
    expect(backend.readSync(absent.dataId)).toEqual(new Float32Array([1, 2]));
    expect(backend.readSync(supplied.dataId)).toEqual(new Float32Array([3, 3]));
    [x, mean, variance, scale, offset, omitted, absent, supplied].forEach(
        t => backend.disposeData(t.dataId));
    expect(backend.numDataIds()).toBe(0);
  });
});


describe('shared range tensor creation', () => {
  it('keeps integer and empty float payloads in the destination backend', () => {
    const backend = new MathBackendCPU();
    const ints = range({backend, attrs: {start: 3, stop: -2, step: 1, dtype: 'int32'}});
    const empty = rangeTensor({start: 2, stop: 2, step: 1, dtype: 'float32'}, backend);
    expect(rangeConfig.kernelFunc).toBe(range);
    expect(ints.dtype).toBe('int32');
    expect(ints.shape).toEqual([5]);
    expect(backend.readSync(ints.dataId)).toEqual(new Int32Array([3, 2, 1, 0, -1]));
    expect(empty.dtype).toBe('float32');
    expect(empty.shape).toEqual([0]);
    expect(backend.readSync(empty.dataId)).toEqual(new Float32Array(0));
    backend.disposeData(ints.dataId);
    backend.disposeData(empty.dataId);
  });
});


describe('CPU attribute-only kernel invocation', () => {
  it('preserves registered function identity and both invocation forms', () => {
    const backend = new MathBackendCPU();
    const fillAttrs = {shape: [2], value: 7, dtype: 'int32' as const};
    const linAttrs = {start: 1, stop: 3, num: 3};
    const rangeAttrs = {start: 0, stop: 4, step: 2, dtype: 'int32' as const};
    expect(fillConfig.kernelFunc).toBe(fill);
    expect(linSpaceConfig.kernelFunc).toBe(linSpace);
    expect(rangeConfig.kernelFunc).toBe(range);
    const filled = fill({backend, attrs: fillAttrs});
    const filledDispatch = fill({inputs: {}, backend, attrs: fillAttrs});
    const spaced = linSpace({backend, attrs: linAttrs});
    const spacedDispatch = linSpace({inputs: {}, backend, attrs: linAttrs});
    const ranged = range({backend, attrs: rangeAttrs});
    const rangedDispatch = range({inputs: {}, backend, attrs: rangeAttrs});
    expect(backend.readSync(filled.dataId)).toEqual(new Int32Array([7, 7]));
    expect(backend.readSync(filledDispatch.dataId)).toEqual(new Int32Array([7, 7]));
    expect(backend.readSync(spaced.dataId)).toEqual(new Float32Array([1, 2, 3]));
    expect(backend.readSync(spacedDispatch.dataId)).toEqual(new Float32Array([1, 2, 3]));
    expect(backend.readSync(ranged.dataId)).toEqual(new Int32Array([0, 2]));
    expect(backend.readSync(rangedDispatch.dataId)).toEqual(new Int32Array([0, 2]));
    [filled, filledDispatch, spaced, spacedDispatch, ranged, rangedDispatch]
        .forEach(t => backend.disposeData(t.dataId));
    expect(backend.numDataIds()).toBe(0);
  });
});


describe('CPU shared stack and einsum algorithms', () => {
  it('preserves stack ordering, single-input aliasing and contraction values', () => {
    const backend = new MathBackendCPU();
    const a = backend.makeTensorInfo([2], 'float32', new Float32Array([1, 2]));
    const b = backend.makeTensorInfo([2], 'float32', new Float32Array([3, 4]));
    const stacked = pack({inputs: [a, b], backend, attrs: {axis: 1}});
    const single = pack({inputs: [a], backend, attrs: {axis: 0}});
    const dot = einsum({inputs: [a, b], backend, attrs: {equation: 'i,i->'}});
    expect(stacked.shape).toEqual([2, 2]);
    expect(backend.readSync(stacked.dataId)).toEqual(new Float32Array([1, 3, 2, 4]));
    expect(single.shape).toEqual([1, 2]);
    expect(single.dataId).toBe(a.dataId);
    expect(dot.shape).toEqual([]);
    expect(backend.readSync(dot.dataId)).toEqual(new Float32Array([11]));
    [a, b, stacked, single, dot].forEach(t => backend.disposeData(t.dataId));
    expect(backend.numDataIds()).toBe(0);
  });
});

describe('shared progression and dimension expansion', () => {
  it('accumulates the stored float32 value rather than multiplying the index', () => {
    expect(linSpaceImpl(16777216, 16777220, 5))
        .toEqual(new Float32Array(5).fill(16777216));
    expect(rangeImpl(0, 4, 1.5, 'int32')).toEqual(new Int32Array([0, 1, 2]));
    expect(linSpaceImpl(0, 1, 0)).toEqual(new Float32Array(0));
  });

  it('keeps CPU reshape storage and segment scalar dispatch intact', () => {
    const backend = new MathBackendCPU();
    const input = backend.makeTensorInfo([3], 'float32',
        new Float32Array([2, 3, 5]));
    const ids = backend.makeTensorInfo([3], 'int32', new Int32Array([0, 1, 0]));
    const expanded = expandDims({inputs: {input}, backend, attrs: {dim: -1}});
    expect(expanded.shape).toEqual([3, 1]);
    expect(expanded.dataId).toBe(input.dataId);
    expect(backend.refCount(input.dataId)).toBe(2);
    expect(unsortedSegmentSumConfig.kernelFunc).toBe(unsortedSegmentSum);
    const result = unsortedSegmentSum({inputs: {x: input, segmentIds: ids},
      backend, attrs: {numSegments: 2}});
    expect(result.shape).toEqual([2]);
    expect(backend.readSync(result.dataId)).toEqual(new Float32Array([7, 3]));
    [expanded, input, ids, result].forEach(t => backend.disposeData(t.dataId));
    expect(backend.numDataIds()).toBe(0);
  });
});


describe('CPU synchronous string buffer round trip', () => {
  it('reads both raw and encoded string payloads and empty storage', () => {
    const backend = new MathBackendCPU();
    const raw = backend.makeTensorInfo([2], 'string', ['é', '']);
    const encoded = backend.makeTensorInfo([2], 'string', [new Uint8Array([65]), new Uint8Array(0)]);
    const empty = backend.makeTensorInfo([0], 'string', []);
    try {
      expect(backend.bufferSync(raw).values).toEqual(['é', '']);
      expect(backend.bufferSync(encoded).values).toEqual(['A', '']);
      expect(backend.bufferSync(empty).values).toEqual([]);
    } finally {
      backend.disposeData(raw.dataId);
      backend.disposeData(encoded.dataId);
      backend.disposeData(empty.dataId);
    }
  });
});

describe('CPU extracted complex component lifetime', () => {
  it('keeps real and imaginary data alive after concatenation and disposal', () => {
    const backend = new MathBackendCPU();
    const aReal = backend.makeTensorInfo([1], 'float32', new Float32Array([1]));
    const aImag = backend.makeTensorInfo([1], 'float32', new Float32Array([-2]));
    const bReal = backend.makeTensorInfo([1], 'float32', new Float32Array([3]));
    const bImag = backend.makeTensorInfo([1], 'float32', new Float32Array([4]));
    const a = complex({inputs: {real: aReal, imag: aImag}, backend});
    const b = complex({inputs: {real: bReal, imag: bImag}, backend});
    const combined = concat({inputs: [a, b], backend, attrs: {axis: 0}});
    const realPart = real({inputs: {input: combined}, backend});
    const imagPart = imag({inputs: {input: combined}, backend});
    [aReal, aImag, bReal, bImag, a, b, combined].forEach(
        t => backend.disposeData(t.dataId));
    expect(realPart.shape).toEqual([2]);
    expect(imagPart.shape).toEqual([2]);
    expect(backend.readSync(realPart.dataId)).toEqual(new Float32Array([1, 3]));
    expect(backend.readSync(imagPart.dataId)).toEqual(new Float32Array([-2, 4]));
    backend.disposeData(realPart.dataId);
    backend.disposeData(imagPart.dataId);
    expect(backend.numDataIds()).toBe(0);
  });
});


describe('shared string n-gram storage adapter', () => {
  it('preserves encoded tokens, split shape and output types', () => {
    const backend = new MathBackendCPU();
    const data = backend.makeTensorInfo([2], 'string',
        [new Uint8Array([97]), new Uint8Array([98])]);
    const dataSplits = backend.makeTensorInfo([2], 'int32', new Int32Array([0, 2]));
    const attrs = {separator: ' ', nGramWidths: [2], leftPad: '', rightPad: '',
                   padWidth: 0, preserveShortSequences: false};
    const [grams, splits] = stringNGrams({inputs: {data, dataSplits}, backend, attrs});
    expect(grams.shape).toEqual([1]);
    expect(grams.dtype).toBe('string');
    expect(backend.requireValues(grams.dataId)).toEqual([new Uint8Array([97, 32, 98])]);
    expect(splits.shape).toEqual([2]);
    expect(splits.dtype).toBe('int32');
    expect(backend.requireValues(splits.dataId)).toEqual(new Int32Array([0, 1]));
    expect(() => stringNGrams({inputs: {data: dataSplits, dataSplits}, backend, attrs}))
        .toThrowError('StringNGrams requires encoded string data.');
    expect(() => stringNGrams({inputs: {data, dataSplits: data}, backend, attrs}))
        .toThrowError('StringNGrams requires int32 data splits.');
    [data, dataSplits, grams, splits].forEach(t => backend.disposeIntermediateTensorInfo(t));
    expect(backend.numDataIds()).toBe(0);
  });
});

describe('CPU fused convolution without optional operands', () => {
  it('keeps convolution and activation output ownership without bias or PReLU', () => {
    const backend = new MathBackendCPU();
    const x = backend.makeTensorInfo([1, 1, 2, 1], 'float32', new Float32Array([-2, 3]));
    const filter = backend.makeTensorInfo([1, 1, 1, 1], 'float32', new Float32Array([2]));
    const out = fusedConv2D({inputs: {x, filter}, backend,
      attrs: {strides: 1, pad: 0, dataFormat: 'NHWC', dilations: 1,
        dimRoundingMode: 'floor', activation: 'relu'}});
    expect(backend.readSync(out.dataId)).toEqual(new Float32Array([0, 6]));
    [x, filter, out].forEach(tensor => backend.disposeData(tensor.dataId));
    expect(backend.numDataIds()).toBe(0);
  });
});

describe('CPU draw context defaults', () => {
  it('uses the default 2d context and rejects a missing or unsupported context', () => {
    const backend = new MathBackendCPU();
    const image = backend.makeTensorInfo([1, 1, 3], 'float32',
        new Float32Array([0, 0, 0]));
    const canvas = jasmine.createSpyObj<HTMLCanvasElement>('canvas', ['getContext']);
    canvas.getContext.and.returnValue(null);
    try {
      expect(() => draw({inputs: {image}, backend, attrs: {canvas}}))
          .toThrowError('Could not get the context with 2d type.');
      const args: readonly (string|CanvasRenderingContext2DSettings)[] =
          canvas.getContext.calls.argsFor(0);
      expect(args).toEqual(['2d', {}]);
      expect(() => draw({inputs: {image}, backend,
        attrs: {canvas, options: {contextOptions: {contextType: 'webgl'}}}}))
          .toThrowError('Context type webgl is not supported by the CPU backend.');
      expect(canvas.getContext).toHaveBeenCalledTimes(1);
    } finally {
      backend.disposeData(image.dataId);
    }
    expect(backend.numDataIds()).toBe(0);
  });
});


describe('CPU ordered kernel and bincount defaults', () => {
  it('rejects missing ordered attributes before inspecting inputs', () => {
    const backend = new MathBackendCPU();
    expect(() => concat({inputs: {}, backend}))
        .toThrowError('Concat requires a number axis attribute.');
    expect(() => pack({inputs: {}, backend}))
        .toThrowError('Pack requires a number axis attribute.');
    expect(() => einsum({inputs: {}, backend}))
        .toThrowError('Einsum requires a string equation attribute.');
    expect(backend.numDataIds()).toBe(0);
  });

  it('retains count accumulation by default and binary counts when requested', () => {
    const backend = new MathBackendCPU();
    const x = backend.makeTensorInfo([1, 3], 'int32', new Int32Array([0, 0, 2]));
    const weights = backend.makeTensorInfo([0], 'int32', new Int32Array(0));
    const omitted = denseBincount({inputs: {x, weights}, backend, attrs: {size: 3}});
    const count = denseBincount({inputs: {x, weights}, backend,
      attrs: {size: 3, binaryOutput: false}});
    const binary = denseBincount({inputs: {x, weights}, backend,
      attrs: {size: 3, binaryOutput: true}});
    expect(omitted.shape).toEqual([1, 3]);
    expect(backend.readSync(omitted.dataId)).toEqual(new Int32Array([2, 0, 1]));
    expect(backend.readSync(count.dataId)).toEqual(new Int32Array([2, 0, 1]));
    expect(backend.readSync(binary.dataId)).toEqual(new Int32Array([1, 0, 1]));
    [x, weights, omitted, count, binary].forEach(t => backend.disposeData(t.dataId));
    expect(backend.numDataIds()).toBe(0);
  });
});


describe('CPU unary adapter boundary contracts', () => {
  it('retains original numeric storage, optional attributes and output dtype', () => {
    const backend = new MathBackendCPU();
    const values = new Int32Array([0, -2, 3]);
    const input = backend.makeTensorInfo([3], 'int32', values);
    const attrs = {tag: 'fixture'};
    const received: ArrayLike<number>[] = [];
    const attributeKinds: string[] = [];
    const suppliedAttributes: NamedAttrMap[] = [];
    const kernel = unaryKernelFuncFromImpl<number, number>(
        // CG305: Capture optional attributes to test the distinction between omitted, null and supplied values.
        //@cg-expect-error
        'Fixture', (data, dtype, options) => {
          received.push(data);
          attributeKinds.push(options === null ? 'null' : typeof options);
          if (options != null) {
            suppliedAttributes.push(options);
          }
          expect(dtype).toBe('int32');
          return values;
        });
    const outputs: TensorInfo[] = [];
    try {
      for (const result of [
        kernel({inputs: {x: input}, backend}),
        kernel({inputs: {x: input}, backend, attrs: null}),
        kernel({inputs: {x: input}, backend, attrs})
      ]) {
        if (Array.isArray(result)) {throw new Error('Expected one output');}
        outputs.push(result);
        expect(result.dtype).toBe('int32');
        expect(result.shape).toBe(input.shape);
        expect(Object.is(backend.requireValues(result.dataId), values)).toBeTrue();
      }
      expect(received.length).toBe(3);
      for (const data of received) {
        expect(data).toBe(values);
      }
      expect(attributeKinds).toEqual(['undefined', 'null', 'object']);
      expect(suppliedAttributes.length).toBe(1);
      expect(test_util.requiredTestElement(suppliedAttributes, 0)).toBe(attrs);
      const explicit = unaryKernelFunc<number, number>('Flag', x => Number(x > 0), 'bool');
      const result = explicit({inputs: {x: input}, backend});
      if (Array.isArray(result)) {throw new Error('Expected one output');}
      outputs.push(result);
      expect(result.dtype).toBe('bool');
      expect(backend.readSync(result.dataId)).toEqual(new Uint8Array([0, 0, 1]));
    } finally {
      for (const tensor of [input, ...outputs]) {backend.disposeData(tensor.dataId);}
    }
    expect(backend.numDataIds()).toBe(0);
  });

  it('decodes UTF-8 strings before the callback and rejects complex or invalid string storage', () => {
    const backend = new MathBackendCPU();
    const input = backend.makeTensorInfo([2], 'string', ['é', '']);
    const invalid = backend.makeTensorInfo([1], 'string', new Float32Array([1]));
    const complexInput = backend.makeTensorInfo([1], 'complex64');
    const calls: string[] = [];
    const kernel = unaryKernelFunc<string, string>('StringFixture', value => {
      calls.push(value);
      return value + '!';
    });
    try {
      const result = kernel({inputs: {x: input}, backend});
      if (Array.isArray(result)) {throw new Error('Expected one output');}
      try {
        expect(backend.bufferSync(result).values).toEqual(['é!', '!']);
        expect(calls).toEqual(['é', '']);
        expect(() => kernel({inputs: {x: invalid}, backend})).toThrowError(/not an instance of Array/);
        expect(() => kernel({inputs: {x: complexInput}, backend})).toThrowError(/does not support complex64/);
        expect(calls).toEqual(['é', '']);
      } finally {backend.disposeData(result.dataId);}
    } finally {
      for (const tensor of [input, invalid, complexInput]) {backend.disposeData(tensor.dataId);}
    }
    expect(backend.numDataIds()).toBe(0);
  });

  it('preserves the missing and null storage record values without synthesising components', () => {
    const backend = new MathBackendCPU();
    const absent = backend.makeTensorInfo([1], 'float32');
    const explicit = backend.makeTensorInfo([1], 'float32', null);
    try {
      const a = backend.data.get(absent.dataId);
      const b = backend.data.get(explicit.dataId);
      expect(Object.keys(a)).toEqual(['values', 'dtype', 'refCount']);
      const absentDescriptor = Object.getOwnPropertyDescriptor(a, 'values') ?? null;
      const explicitDescriptor = Object.getOwnPropertyDescriptor(b, 'values') ?? null;
      if (absentDescriptor == null || explicitDescriptor == null) {
        throw new Error('Expected own values properties on both records.');
      }
      expect(Object.keys(absentDescriptor)).toContain('value');
      expect(Object.keys(explicitDescriptor)).toContain('value');
      expect(test_util.inspectTestOwnProperty(a, 'values').kind).toBe('undefined');
      expect(test_util.inspectTestOwnProperty(b, 'values').kind).toBe('null');
      expect(Object.getOwnPropertyDescriptor(a, 'complexTensorInfos') ?? null).toBeNull();
      expect(() => backend.requireValues(absent.dataId)).toThrowError(/no stored values/);
      expect(() => backend.requireValues(explicit.dataId)).toThrowError(/no stored values/);
    } finally {
      backend.disposeData(absent.dataId);
      backend.disposeData(explicit.dataId);
    }
    expect(backend.numDataIds()).toBe(0);
  });
});

describe('CPU fused depthwise optional operands', () => {
  it('retains bias and alpha semantics and disposes intermediate convolution results', () => {
    const backend = new MathBackendCPU();
    const x = backend.makeTensorInfo([1, 1, 2, 1], 'float32', new Float32Array([-2, 3]));
    const filter = backend.makeTensorInfo([1, 1, 1, 1], 'float32', new Float32Array([2]));
    const bias = backend.makeTensorInfo([1], 'float32', new Float32Array([1]));
    const weights = backend.makeTensorInfo([1], 'float32', new Float32Array([0.5]));
    const attrs: KernelAttributes<FusedDepthwiseConv2DAttrs> = {
      strides: 1, pad: 0, dataFormat: 'NHWC', dilations: 1, dimRoundingMode: 'floor', activation: 'leakyrelu'
    };
    const outputs: TensorInfo[] = [];
    try {
      outputs.push(fusedDepthwiseConv2D({inputs: {x, filter}, backend, attrs}));
      outputs.push(fusedDepthwiseConv2D({inputs: {x, filter, bias: null}, backend,
        attrs: {...attrs, leakyreluAlpha: null}}));
      outputs.push(fusedDepthwiseConv2D({inputs: {x, filter, bias}, backend,
        attrs: {...attrs, leakyreluAlpha: 0}}));
      outputs.push(fusedDepthwiseConv2D({inputs: {x, filter, bias, preluActivationWeights: weights}, backend,
        attrs: {...attrs, activation: 'prelu'}}));
      const values = outputs.map(t => backend.readSync(t.dataId));
      expect(test_util.requiredTestElement(values, 0)).toEqual(new Float32Array([NaN, 6]));
      expect(test_util.requiredTestElement(values, 1)).toEqual(new Float32Array([-0, 6]));
      expect(test_util.requiredTestElement(values, 2)).toEqual(new Float32Array([-0, 7]));
      expect(test_util.requiredTestElement(values, 3)).toEqual(new Float32Array([-1.5, 7]));
      expect(backend.numDataIds()).toBe(8);
      expect(() => applyActivation(backend, x, 'prelu')).toThrowError(TypeError);
      expect(() => applyActivation(backend, x, 'prelu', null)).toThrowError(TypeError);
    } finally {
      for (const tensor of [x, filter, bias, weights, ...outputs]) {backend.disposeData(tensor.dataId);}
    }
    expect(backend.numDataIds()).toBe(0);
  });
});

describe('CPU required kernel attribute contracts', () => {
  it('retains step alpha and clipping bounds at the registry callback', () => {
    const backend = new MathBackendCPU();
    const x = backend.makeTensorInfo([4], 'float32',
        new Float32Array([-2, 0, 3, NaN]));
    const stepped = step({inputs: {x}, backend, attrs: {alpha: 0.25}});
    const clipped = clipByValue({inputs: {x}, backend,
      attrs: {clipValueMin: -1, clipValueMax: 2}});
    if (Array.isArray(stepped) || Array.isArray(clipped)) {
      throw new Error('Expected one output for each unary kernel.');
    }
    expect(backend.readSync(stepped.dataId))
        .toEqual(new Float32Array([0.25, 0.25, 1, NaN]));
    expect(backend.readSync(clipped.dataId))
        .toEqual(new Float32Array([-1, 0, 2, NaN]));
    [x, stepped, clipped].forEach(t => backend.disposeData(t.dataId));
    expect(backend.numDataIds()).toBe(0);
  });

  it('retains the registered pooling pair and batch index attributes', () => {
    const backend = new MathBackendCPU();
    const x = backend.makeTensorInfo([2, 2, 2, 1], 'float32',
        new Float32Array([1, 4, 2, 3, 8, 5, 7, 6]));
    const result = maxPoolWithArgmaxConfig.kernelFunc({inputs: {x}, backend,
      attrs: {filterSize: 2, strides: 2, pad: 'valid', includeBatchInIndex: true}});
    if (!Array.isArray(result)) {
      throw new Error('Expected pooled values and indexes.');
    }
    expect(result.length).toBe(2);
    expect(result.map(t => Array.from(backend.readSync(t.dataId) as Float32Array)))
        .toEqual([[4, 8], [1, 4]]);
    [x, ...result].forEach(t => backend.disposeData(t.dataId));
    expect(backend.numDataIds()).toBe(0);
  });

  it('retains empty regex input even when attributes are omitted', () => {
    expect(staticRegexReplaceImpl([], 'string')).toEqual([]);
  });
});
