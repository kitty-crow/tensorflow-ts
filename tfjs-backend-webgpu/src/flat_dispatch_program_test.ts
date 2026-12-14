/**
 * @license
 * Copyright 2019 Google LLC. All Rights Reserved.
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

import {copyPixelChannels, copyReadbackChannels} from './kernels/pixel_channels';
import {BatchNormProgram} from './batchnorm_webgpu';
import {fusedBatchNormConfig} from './kernels/FusedBatchNorm';
import {mirrorPadConfig} from './kernels/MirrorPad';
import {MirrorPadProgram} from './mirror_pad_webgpu';
import {BincountProgram} from './bincount_webgpu';
import {DepthToSpaceProgram} from './depth_to_space_webgpu';
import {FromPixelsProgram} from './from_pixels_webgpu';
import {completePipelineCache, gpuTimestampMilliseconds, requireGPUBuffer, WebGPUBackend} from './backend_webgpu';
import {drawAlpha, registeredDrawAlpha} from './kernels/Draw';
import {fusedDepthwiseConv2D} from './kernels/FusedDepthwiseConv2D';
import {concat} from './kernels/Concat';
import {pack} from './kernels/Pack';
import {einsum} from './kernels/Einsum';
import {all} from './kernels/All';
import {any} from './kernels/Any';
import {mean} from './kernels/Mean';
import {min} from './kernels/Min';
import {prod} from './kernels/Prod';
import {sum} from './kernels/Sum';
import {shaderEntry, symbolicallyComputeStrides} from './shader_util';
import {concatOffsetUniforms} from './kernels/Concat_impl';
import {MatMulPackedProgram} from './matmul_packed_webgpu';
import {MatMulReduceProgram} from './matmul_reduce_webgpu';
import {MatMulSmallOutputSizeProgram} from './matmul_small_output_size_webgpu';
import {Conv2DNaiveProgram} from './conv2d_naive_webgpu';
import {AddNPackedProgram} from './addn_packed_webgpu';
import {GatherProgram} from './gather_webgpu';
import {SliceProgram} from './slice_webgpu';
import {MatMulSplitKProgram} from './matmul_splitK_webgpu';
import {computeDispatch, computeWorkgroupSizeForConv2d, computeWorkPerThreadForConv2d, computeWorkgroupInfoForMatMul, MatMulProgramType, requiredWebGPUFeatures, selectMatMulProgramType} from './webgpu_util';
import {TileProgram} from './tile_webgpu';
import {TransposeSharedProgram} from './transpose_shared_webgpu';
import {TransposeProgram} from './transpose_webgpu';
import {getCoordsFromIndexSnippet, getMainHeaderString, shouldPrintShader, WebGPUProgram} from './webgpu_program';
import {BufferManager} from './buffer_manager';
import {TextureManager} from './texture_manager';
import {Conv2DDerInputProgram} from './conv_backprop_webgpu';
import {DepthwiseConv2DProgram} from './depthwise_conv2d_webgpu';
import {binaryVariableComponents} from './binary_op_webgpu';
import {BinaryOpType, getBinaryOpString} from './binary_op_util';
import {UnaryOpType, getUnaryOpString} from './unary_op_util';
import {Conv2DMMProgram} from './conv2d_mm_webgpu';
import {Conv2DDerInputMMProgram} from './conv_backprop_mm_webgpu';
import {fusedConv2d} from './kernels/FusedConv2D';
import {_fusedMatMul} from './kernels/_FusedMatMul';
import {SoftmaxProgram} from './softmax_webgpu';
import {Pool2DProgram, Pool3DProgram} from './pool_webgpu';
import {CropAndResizeProgram} from './crop_and_resize_webgpu';
import {backend_util, DataType, env, FusedConv2DAttrs, KernelAttributes, TensorInfo, test_util} from '@tensorflow/tfjs-core';
import {pool2DBackpropUniforms, pool3DBackpropUniforms} from './kernels/pool_backprop_uniforms';
import {makeSelectedIndices, readNonMaxSuppressionInputs} from './kernels/non_max_suppression_util';
import {ClipVec4Program} from './clip_vec4_webgpu';
import {FillProgram} from './fill_webgpu';
import {fill as gpuFill, fillConfig} from './kernels/Fill';
import {linSpace as gpuLinSpace, linSpaceConfig} from './kernels/LinSpace';
import {range as gpuRange, rangeConfig} from './kernels/Range';
import {OneHotProgram} from './onehot_webgpu';
import {ReduceProgram} from './reduce_webgpu';
import {ResizeBilinearProgram} from './resize_bilinear_webgpu';
import {ResizeNearestNeighborProgram} from './resize_nearest_neighbor_webgpu';
import {dispatchResize} from './kernels/resize_dispatch';
import {MergeProgram, SwapProgram} from './top_k_webgpu';
import {topK} from './kernels/TopK';
import {SparseSegmentIdCountProgram, SparseSegmentSumProgram} from './sparse_segment_reduce_webgpu';
import {UnsortedSegmentSumProgram} from './unsorted_segment_sum_webgpu';
import {resizeBackpropGeometry} from './kernels/resize_backprop_geometry';

type RecordedWebGPUDispatch = {
  program: WebGPUProgram;
  inputs: TensorInfo[];
  uniforms: {type: string, data: number[]}[];
};

/** Capture only the arguments under test, without optional spy tuple elements. */
function captureWebGPUDispatch(
    backend: jasmine.SpyObj<WebGPUBackend>, result: TensorInfo):
    () => RecordedWebGPUDispatch {
  const calls: RecordedWebGPUDispatch[] = [];
  backend.runWebGPUProgram.and.callFake((program, inputs, dtype, uniforms: {type: string, data: number[]}[]) => {
    if (uniforms == null) {
      throw new Error('Expected explicit program uniforms.');
    }
    calls.push({program, inputs, uniforms});
    return result;
  });
  return () => test_util.requiredTestElement(calls, calls.length - 1);
}

describe('WebGPU TopK CPU fallback contract', () => {
  it('keeps the requested value and index ordering on CPU fallback', () => {
    const backend = jasmine.createSpyObj<WebGPUBackend>('topK backend',
        ['shouldExecuteOnCPU', 'readSync', 'makeTensorInfo']);
    backend.shouldExecuteOnCPU.and.returnValue(true);
    backend.readSync.and.returnValue(new Float32Array([3, 1, 5, 2]));
    backend.makeTensorInfo.and.callFake((shape, dtype) =>
        ({dataId: {}, shape, dtype}));
    const input: TensorInfo = {dataId: {}, shape: [1, 4], dtype: 'float32'};
    const result = topK({inputs: {x: input}, backend, attrs: {k: 2, sorted: true}});
    expect(result.map(value => [value.shape, value.dtype]))
        .toEqual([[[1, 2], 'float32'], [[1, 2], 'int32']]);
    // CG305: The Jasmine dispatch spy records arbitrary invocation argument lists.
    //@cg-expect-error
    const calls = backend.makeTensorInfo.calls.allArgs();
    // CG305: The first recorded invocation's value argument is checked against the expected float output.
    //@cg-expect-error
    expect(Array.from(test_util.requiredTestElement(calls, 0)[2] as Float32Array))
        .toEqual([5, 3]);
    // CG305: The second recorded invocation's value argument is checked against the expected integer output.
    //@cg-expect-error
    expect(Array.from(test_util.requiredTestElement(calls, 1)[2] as Int32Array))
        .toEqual([2, 0]);
  });
});

describe('WebGPU TopK bitonic scheduling', () => {
  it('preserves sort, merge and rebuild uniforms and disposes replaced indices', () => {
    const backend = jasmine.createSpyObj<WebGPUBackend>('bitonic backend',
        ['shouldExecuteOnCPU', 'runWebGPUProgram', 'incRef', 'disposeData']);
    backend.shouldExecuteOnCPU.and.returnValue(false);
    const source: TensorInfo = {dataId: {}, shape: [1, 8], dtype: 'float32'};
    const passes: Array<{kind: string, shape: number[], uniforms: number[][]}> = [];
    const passIds: TensorInfo['dataId'][] = [];
    // CG305: The GPU spy implements the optional uniform argument contract.
    //@cg-expect-error
    backend.runWebGPUProgram.and.callFake((program, inputs, dtype, uniforms) => {
      const result: TensorInfo = {dataId: {}, shape: program.outputShape, dtype};
      if (program instanceof SwapProgram || program instanceof MergeProgram) {
        passes.push({kind: program instanceof SwapProgram ? 'swap' : 'merge',
          shape: program.outputShape, uniforms: (uniforms ?? []).map(u => u.data)});
        const previous = passIds.length === 0 ? source.dataId :
            test_util.requiredTestElement(passIds, passIds.length - 1);
        expect(test_util.requiredTestElement(inputs, 0).dataId).toBe(source.dataId);
        expect(test_util.requiredTestElement(inputs, 1).dataId).toBe(previous);
        passIds.push(result.dataId);
      }
      return result;
    });
    const result = topK({inputs: {x: source}, backend, attrs: {k: 2, sorted: true}});
    expect(passes).toEqual([
      {kind: 'swap', shape: [1, 8], uniforms: [[8], [1], [-Infinity], [2], [1]]},
      {kind: 'merge', shape: [1, 4], uniforms: [[8], [0], [2]]},
      {kind: 'swap', shape: [1, 4], uniforms: [[8], [0], [-Infinity], [2], [1]]},
      {kind: 'merge', shape: [1, 2], uniforms: [[8], [0], [2]]},
      {kind: 'swap', shape: [1, 2], uniforms: [[8], [0], [-Infinity], [2], [1]]}
    ]);
    for (const id of passIds) {
      expect(backend.disposeData).toHaveBeenCalledWith(id);
    }
    expect(result.map(tensor => [tensor.shape, tensor.dtype]))
        .toEqual([[[1, 2], 'float32'], [[1, 2], 'int32']]);
    expect(source.shape).toEqual([1, 8]);
  });
});

describe('concat prefix width uniforms', () => {
  it('preserves zero widths and omits the final matrix width', () => {
    expect(concatOffsetUniforms([[1, 2]])).toEqual([]);
    expect(concatOffsetUniforms([[1, 2], [1, 0], [1, 3], [1, 7]]))
        .toEqual([{type: 'int32', data: [2]}, {type: 'int32', data: [2]},
          {type: 'int32', data: [5]}]);
  });
});

describe('flat WebGPU program dispatch', () => {
  it('preserves specialised pixel, bin count and ordinary dispatch metadata', () => {
    const shape = [1, 257, 1, 3];
    const depth = new DepthToSpaceProgram(shape, 'NHWC');
    expect(depth.outputShape).toBe(shape);
    expect(depth.dispatch).toEqual([13, 1, 1]);
    expect(depth.getUserCode()).toContain('getX(b, in_h, in_w, in_d)');
    expect(new DepthToSpaceProgram(shape, 'NCHW').getUserCode())
        .toContain('getX(b, in_d, in_h, in_w)');
    const pixels = new FromPixelsProgram([1, 257, 3], 3, true);
    expect(pixels.dispatch).toEqual([2, 1, 1]);
    expect(pixels.getUserCode()).toContain('texture_external');
    expect('size' in pixels).toBe(false);
    const bins = new BincountProgram([65], true);
    expect(bins.dispatch).toEqual([2, 1, 1]);
    expect(bins.variableNames).toEqual(['x', 'w']);
    expect(bins.atomic).toBe(true);
    expect('size' in bins).toBe(false);
    expect(new BincountProgram([0], false, true).dispatch).toEqual([0, 1, 1]);
    expect(new BincountProgram([1], false, true).atomic).toBe(false);
    const batch = new BatchNormProgram(shape, [3], [3], [3], null);
    expect(batch.dispatch).toEqual([7, 1, 1]);
    expect(batch.variableNames).toEqual(['x', 'mean', 'variance', 'offset']);
    expect(batch.size).toBe(true);
    expect(batch.getUserCode()).toContain('getOffsetByOutputIndex(index)');
    expect(() => new BatchNormProgram(shape, [2], [3], null, null)).toThrowError();
    const gather = new GatherProgram([1, 1, 2, 1], shape);
    const slice = new SliceProgram([0, 0, 0, 0], shape);
    expect(gather.outputShape).toBe(shape);
    expect(slice.outputShape).toBe(shape);
    expect(gather.dispatch).toEqual(depth.dispatch);
    expect(slice.dispatch).toEqual(depth.dispatch);
    expect(slice.workPerThread).toBe(1);
    expect(gather.size && slice.size).toBe(true);
  });
  it('dispatches atomic segment kernels over input rather than output', () => {
    const shape = [2, 3];
    const sparse = new SparseSegmentSumProgram(shape, 129, 'float32');
    const count = new SparseSegmentIdCountProgram(2, [129]);
    const unsorted = new UnsortedSegmentSumProgram([1, 129], shape, 'int32');
    expect(sparse.outputShape).toBe(shape);
    expect(count.outputShape).toEqual([2]);
    expect(unsorted.outputShape).toBe(shape);
    for (const program of [sparse, count, unsorted]) {
      expect(program.dispatch).toEqual([3, 1, 1]);
      expect(program.atomic).toBe(true);
      expect('size' in program).toBe(false);
    }
    expect(sparse.dispatchLayout).toEqual({x: [0]});
    expect(unsorted.dispatchLayout).toEqual({x: [0, 1]});
    expect(new SparseSegmentIdCountProgram(2, [0]).dispatch).toEqual([0, 1, 1]);
    expect(sparse.getUserCode()).toContain('uniforms.sparseSize');
    expect(unsorted.getUserCode()).toContain('uniforms.xSize');
  });
  it('retains shape identity and scalar and empty dispatches', () => {
    const shape: number[] = [];
    const scalar = new FillProgram(shape);
    expect(scalar.outputShape).toBe(shape);
    expect(scalar.dispatchLayout).toEqual({x: []});
    expect(scalar.dispatch).toEqual([1, 1, 1]);
    expect(new FillProgram([0, 3]).dispatch).toEqual([0, 1, 1]);
    expect(scalar.variableNames).toEqual([]);
    expect(scalar.size).toBe(true);
  });

  it('uses the supplied workgroup and vector width for dispatch', () => {
    const program = new ClipVec4Program([257]);
    expect(program.dispatch).toEqual([2, 1, 1]);
    expect(program.workgroupSize).toEqual([64, 1, 1]);
    expect(program.workPerThread).toBe(4);
    expect(program.outputComponent).toBe(4);
    expect(program.variableNames).toEqual(['A']);
    expect(program.shaderKey).toBe('clipVec4');
  });

  it('keeps mutable metadata separate per instance', () => {
    const first = new FillProgram([65]);
    const second = new FillProgram([65]);
    first.variableNames.push('test');
    first.workgroupSize[0] = 1;
    first.dispatchLayout.x.push(1);
    first.dispatch[0] = 7;
    expect(second.variableNames).toEqual([]);
    expect(second.workgroupSize).toEqual([64, 1, 1]);
    expect(second.dispatchLayout).toEqual({x: [0]});
    expect(second.dispatch).toEqual([2, 1, 1]);
  });

  it('preserves operation-specific metadata and shader text', () => {
    const oneHot = new OneHotProgram(5, 13);
    expect(oneHot.outputShape).toEqual([5, 13]);
    expect(oneHot.dispatch).toEqual([2, 1, 1]);
    expect(oneHot.shaderKey).toBe('onehot');
    expect(oneHot.getUserCode()).toContain('uniforms.offValue');
    const resize = new ResizeBilinearProgram([1, 2, 3, 4], 5, 6);
    expect(resize.outputShape).toEqual([1, 5, 6, 4]);
    expect(resize.dispatch).toEqual([2, 1, 1]);
    expect(resize.shaderKey).toBe('resizeBilinear');
  });

  it('preserves distinct top-k passes and their workgroup geometry', () => {
    const shape = [1, 257];
    const swap = new SwapProgram(shape);
    const merge = new MergeProgram(shape);
    expect(swap.outputShape).toBe(shape);
    expect(merge.outputShape).toBe(shape);
    expect(swap.dispatch).toEqual([2, 1, 1]);
    expect(merge.dispatch).toEqual([2, 1, 1]);
    expect(swap.shaderKey).toBe('swap');
    expect(merge.shaderKey).toBe('merge');
    expect(swap.getUserCode()).not.toBe(merge.getUserCode());
  });
});

describe('reduction dispatch selection', () => {
  it('preserves the six axis-based reduction kernel adapters', () => {
    const limits = jasmine.createSpyObj<GPUSupportedLimits>(
        'limits', [], {maxComputeWorkgroupSizeX: 256});
    const device = jasmine.createSpyObj<GPUDevice>('device', [], {limits});
    const backend = jasmine.createSpyObj<WebGPUBackend>('backend',
        ['shouldExecuteOnCPU', 'runWebGPUProgram', 'incRef', 'disposeData'], {device});
    backend.shouldExecuteOnCPU.and.returnValue(false);
    const x: TensorInfo = {dataId: {}, shape: [2, 3], dtype: 'int32'};
    const cases: Array<[typeof all, string, DataType]> = [
      [all, 'all', 'bool'], [any, 'any', 'bool'], [mean, 'mean', 'float32'],
      [min, 'min', 'int32'], [prod, 'prod', 'int32'], [sum, 'sum', 'int32']
    ];
    for (const [kernel, name, dtype] of cases) {
      backend.runWebGPUProgram.calls.reset();
      const reduced: TensorInfo = {dataId: {}, shape: [2], dtype};
      backend.runWebGPUProgram.and.returnValue(reduced);
      const result = kernel({inputs: {x}, attrs: {axis: -1, keepDims: true}, backend});
      expect(result).toEqual({dataId: reduced.dataId, shape: [2, 1], dtype});
      const call = backend.runWebGPUProgram.calls.mostRecent();
      // CG305: The Jasmine call record exposes arbitrary arguments; the assertion checks the shader key.
      //@cg-expect-error
      expect(call.args[0].shaderKey).toBe('reduce_' + name);
      // CG305: The Jasmine call record exposes arbitrary arguments; the assertion checks the inputs.
      //@cg-expect-error
      expect(call.args[1]).toEqual([x]);
      // CG305: The Jasmine call record exposes arbitrary arguments; the assertion checks output dtype.
      //@cg-expect-error
      expect(call.args[2]).toBe(dtype);
      // CG305: The Jasmine call record exposes arbitrary arguments; the assertion checks the complete uniform list.
      //@cg-expect-error
      expect(call.args[3]).toEqual([{type: 'int32', data: [3]}]);
      expect(backend.incRef).toHaveBeenCalledWith(reduced.dataId);
      expect(backend.disposeData).toHaveBeenCalledWith(reduced.dataId);
      expect(kernel({inputs: {x}, attrs: {axis: [1], keepDims: false}, backend}).shape)
          .toEqual([2]);
    }
  });
  it('preserves workgroup boundaries and the device limit', () => {
    expect(new ReduceProgram({batchSize: 1, inSize: 4095, outSize: 1, windowSize: 4095}, 'sum', 512)
        .workgroupSize).toEqual([64, 1, 1]);
    expect(new ReduceProgram({batchSize: 1, inSize: 4096, outSize: 1, windowSize: 4096}, 'sum', 512)
        .workgroupSize).toEqual([256, 1, 1]);
    expect(new ReduceProgram({batchSize: 1, inSize: 32768, outSize: 1, windowSize: 32768}, 'sum', 256)
        .workgroupSize).toEqual([256, 1, 1]);
    expect(new ReduceProgram({batchSize: 1, inSize: 32768, outSize: 1, windowSize: 32768}, 'sum', 512)
        .workgroupSize).toEqual([512, 1, 1]);
  });

  it('preserves operation-specific reduction code and initial values', () => {
    const info = {batchSize: 2, inSize: 8, outSize: 1, windowSize: 8};
    expect(new ReduceProgram(info, 'min', 256).getUserCode())
        .toContain('candidate < bestValue');
    expect(new ReduceProgram(info, 'max', 256).getUserCode())
        .toContain('candidate > bestValue');
    expect(new ReduceProgram(info, 'sum', 256).getUserCode())
        .toContain('bestValue = bestValue + candidate');
    expect(new ReduceProgram(info, 'mean', 256).getUserCode())
        .toContain('bestValue / f32(uniforms.reduceSize)');
    expect(new ReduceProgram(info, 'prod', 256).getUserCode())
        .toContain('bestValue = bestValue * candidate');
    expect(new ReduceProgram(info, 'all', 256).getUserCode())
        .toContain('bestValue >= 1.0 && candidate >= 1.0');
    expect(new ReduceProgram(info, 'any', 256).getUserCode())
        .toContain('bestValue >= 1.0 || candidate >= 1.0');
  });
});

describe('shared resize gradient geometry', () => {
  it('preserves the ordinary scale and gradient search window', () => {
    expect(resizeBackpropGeometry([1, 3, 5, 1], [1, 6, 10, 1], false))
        .toEqual({effectiveXSize: [3, 5], effectiveYSize: [6, 10],
          heightScale: 0.5, widthScale: 0.5, invHeightScale: 2,
          invWidthScale: 2, winHeight: 6, winWidth: 6});
  });

  it('only subtracts endpoints when the corresponding output exceeds one', () => {
    expect(resizeBackpropGeometry([1, 3, 5, 1], [1, 5, 1, 1], true))
        .toEqual({effectiveXSize: [2, 5], effectiveYSize: [4, 1],
          heightScale: 0.5, widthScale: 5, invHeightScale: 2,
          invWidthScale: 0.2, winHeight: 6, winWidth: 4});
  });
});

describe('WebGPU NMS synchronous preparation', () => {
  it('warns once and retains empty numeric input and output arrays', () => {
    const boxes: TensorInfo = {dataId: {}, shape: [0, 4], dtype: 'float32'};
    const scores: TensorInfo = {dataId: {}, shape: [0], dtype: 'float32'};
    const emptyBoxes = new Float32Array(0);
    const emptyScores = new Float32Array(0);
    const warn = spyOn(console, 'warn');
    const reads: TensorInfo['dataId'][] = [];
    const [boxData, scoreData] = readNonMaxSuppressionInputs(boxes, scores, {
      readSync(dataId) {
        reads.push(dataId);
        return dataId === boxes.dataId ? emptyBoxes : emptyScores;
      }
    });
    expect(warn).toHaveBeenCalledTimes(1);
    expect(warn).toHaveBeenCalledWith(
        'tf.nonMaxSuppression() in webgpu locks the UI thread. ' +
        'Call tf.nonMaxSuppressionAsync() instead');
    expect(reads).toEqual([boxes.dataId, scores.dataId]);
    expect(boxData).toBe(emptyBoxes);
    expect(scoreData).toBe(emptyScores);
    const output = makeSelectedIndices({
      // CG305: The allocator fixture implements the backend's optional value parameter.
      //@cg-expect-error
      makeTensorInfo(shape, dtype, data) {
        // CG305: The fixture checks that the actual allocated values are an empty typed array.
        //@cg-expect-error
        expect(data).toEqual(new Int32Array(0));
        return {dataId: {}, shape, dtype};
      }
    }, []);
    expect(output.shape).toEqual([0]);
    expect(output.dtype).toBe('int32');
  });
});

describe('WebGPU pooling backprop uniform layout', () => {
  it('retains 2D dilation and reversed padding in shader order', () => {
    const info = backend_util.computePool2DInfo(
        [1, 5, 6, 2], [3, 2], [2, 3], 1, 'valid');
    expect(pool2DBackpropUniforms(info)).toEqual([
      {type: 'int32', data: [2, 3]},
      {type: 'int32', data: [2, 1]},
      {type: 'int32', data: [1, 1]},
      {type: 'int32', data: [3, 2]},
      {type: 'int32', data: [2]},
      {type: 'int32', data: [2]}
    ]);
  });

  it('retains the distinct 3D uniform order and asymmetric padding', () => {
    const info = backend_util.computePool3DInfo(
        [1, 5, 6, 7, 2], [2, 3, 4], [2, 3, 2], 1, 'same');
    expect(pool3DBackpropUniforms(info)).toEqual([
      {type: 'int32', data: [2, 3, 2]},
      {type: 'int32', data: [1, 2, 2]},
      {type: 'int32', data: [2, 3, 4]},
      {type: 'int32', data: [3]},
      {type: 'int32', data: [2]},
      {type: 'int32', data: [4]}
    ]);
  });

  it('does not share mutable arrays between average and maximum dispatches', () => {
    const info = backend_util.computePool3DInfo(
        [1, 4, 4, 4, 1], 2, 1, 1, 'valid');
    const average = pool3DBackpropUniforms(info);
    test_util.requiredTestElement(average, 0).data[0] = 99;
    average.push({type: 'float32', data: [0.125]});
    const maximum = pool3DBackpropUniforms(info);
    expect(maximum.length).toBe(6);
    expect(test_util.requiredTestElement(maximum, 0)).toEqual({type: 'int32', data: [1, 1, 1]});
  });
});

describe('checked WebGPU program dimensions', () => {
  it('retains softmax dispatch and the workgroup threshold', () => {
    const small = new SoftmaxProgram([0, 4095]);
    expect(small.dispatch).toEqual([0, 1, 1]);
    expect(small.workgroupSize).toEqual([64, 1, 1]);
    expect(new SoftmaxProgram([3, 4096]).workgroupSize).toEqual([256, 1, 1]);
    expect(() => new SoftmaxProgram([3])).toThrowError(/Missing dimension/);
  });
  it('retains crop geometry and singleton sampling flags', () => {
    const program = new CropAndResizeProgram(3, [2, 4], [1, 5], 'bilinear');
    expect(program.outputShape).toEqual([2, 1, 5, 3]);
    expect(program.cropHeightBiggerThan1).toBe(false);
    expect(program.cropWidthBiggerThan1).toBe(true);
    expect(program.shaderKey).toBe('cropAndResize_1_false_true');
  });
});

describe('checked WebGPU shader strides', () => {
  it('preserves symbolic order and singleton dispatch axes', () => {
    expect(symbolicallyComputeStrides([2], 'shape')).toEqual([]);
    expect(symbolicallyComputeStrides([2, 0, 1], 'shape'))
        .toEqual(['(shape.y * shape.x)', 'shape.y']);
    expect(() => symbolicallyComputeStrides([0, 6], 'shape')).toThrowError();
  });
  it('preserves coordinate names and uniform strides for rank three', () => {
    const source = getCoordsFromIndexSnippet([2, 3, 4]);
    expect(source).toContain('let d0 = index2 / uniforms.outShapeStrides.x');
    expect(source).toContain('let d2 = index2 - d1 * uniforms.outShapeStrides.y');
    expect(source).toContain('return vec3<i32>(d0,d1,d2)');
    expect(source).not.toContain('undefined');
  });
});

describe('checked WebGPU permutation and tile metadata', () => {
  it('preserves transpose order and zero-sized dimensions', () => {
    const shape = [2, 0, 3];
    const order = [2, 0, 1];
    const transpose = new TransposeProgram(shape, order);
    expect(transpose.outputShape).toEqual([3, 2, 0]);
    expect(transpose.getUserCode()).toContain('coords.y,coords.z,coords.x');
    expect(new TransposeSharedProgram([2, 3], [1, 0]).outputShape)
        .toEqual([3, 2]);
    expect(shape).toEqual([2, 0, 3]);
    expect(order).toEqual([2, 0, 1]);
    expect(() => new TransposeProgram([2, 3], [1, 2])).toThrowError();
  });
  it('retains scalar and zero-sized tiling and checks missing repeats', () => {
    expect(new TileProgram([], []).outputShape).toEqual([]);
    expect(new TileProgram([0, 3], [2, 4]).outputShape).toEqual([0, 12]);
    expect(() => new TileProgram([2, 3], [2])).toThrowError();
    expect(shaderEntry([0], 0)).toBe(0);
    expect(() => shaderEntry([], 0)).toThrowError();
  });
  it('retains a complete three-value matrix shape-fit result', () => {
    const program = new MatMulPackedProgram([1, 8, 4], [1, 8, 8]);
    expect(program.getShapeFit(0, 0, 0)).toEqual([true, true, true]);
    expect(program.getUserCode()).not.toContain('undefined');
  });
});

describe('matmul dispatch branch regression', () => {
  it('preserves independent workgroup and thread reductions', () => {
    expect(computeWorkgroupInfoForMatMul(8, 16, 16, false)).toEqual({
      workgroupSize: [4, 8, 1], elementsPerThread: [4, 1, 1]
    });
    expect(computeWorkgroupInfoForMatMul(8, 16, 16, true)).toEqual({
      workgroupSize: [8, 8, 1], elementsPerThread: [4, 4, 1]
    });
    expect(computeWorkgroupInfoForMatMul(9, 16, 16, false)).toEqual({
      workgroupSize: [4, 8, 1], elementsPerThread: [4, 4, 1]
    });
    expect(computeWorkgroupInfoForMatMul(8, 17, 16, false)).toEqual({
      workgroupSize: [8, 8, 1], elementsPerThread: [4, 1, 1]
    });
  });

  it('keeps vector and scalar split-K dispatch choices distinct', () => {
    const scalar = new MatMulSplitKProgram([1, 3, 5], 7);
    expect(scalar.outputComponent).toBe(1);
    expect(scalar.elementsPerThread).toEqual([1, 1, 128]);
    const vector = new MatMulSplitKProgram([1, 4, 8], 8);
    expect(vector.outputComponent).toBe(4);
    expect(vector.elementsPerThread).toEqual([4, 4, 128]);
  });
});

describe('optional WebGPU device features', () => {
  it('requests only supported feature strings in stable order', () => {
    expect(requiredWebGPUFeatures(new Set<GPUFeatureName>())).toEqual([]);
    expect(requiredWebGPUFeatures(new Set<GPUFeatureName>(['timestamp-query'])))
        .toEqual(['timestamp-query']);
    expect(requiredWebGPUFeatures(new Set<GPUFeatureName>(['bgra8unorm-storage'])))
        .toEqual(['bgra8unorm-storage']);
    expect(requiredWebGPUFeatures(new Set<GPUFeatureName>([
      'bgra8unorm-storage', 'timestamp-query'
    ]))).toEqual(['timestamp-query', 'bgra8unorm-storage']);
  });
});

describe('matrix multiplication program selection', () => {
  it('retains reduction, split-K, small-output and packed thresholds', () => {
    expect(selectMatMulProgramType([1, 8, 16], 2000, 1))
        .toBe(MatMulProgramType.MatMulReduceProgram);
    expect(selectMatMulProgramType([1, 8, 32], 2000, 1))
        .toBe(MatMulProgramType.MatMulSplitKProgram);
    expect(selectMatMulProgramType([1, 8, 32], 1999, 1))
        .toBe(MatMulProgramType.MatMulSmallOutputSizeProgram);
    expect(selectMatMulProgramType([2, 8, 32], 2000, 1))
        .toBe(MatMulProgramType.MatMulSmallOutputSizeProgram);
    expect(selectMatMulProgramType([1, 64, 64], 2000, 1))
        .toBe(MatMulProgramType.MatMulPackedProgram);
  });
});

describe('shader selection contracts', () => {
  it('retains aligned vector widths and scalar broadcasting', () => {
    expect(binaryVariableComponents([2, 4], [2, 4])).toEqual([4, 4]);
    expect(binaryVariableComponents([2, 4], [])).toEqual([4, 1]);
    expect(binaryVariableComponents([], [2, 4])).toEqual([1, 4]);
    expect(binaryVariableComponents([2, 3], [2, 3])).toEqual([1, 1]);
    expect(binaryVariableComponents([2, 4], [2, 1])).toEqual([4, 1]);
    expect(binaryVariableComponents([0], [0])).toEqual([4, 4]);
  });
  it('preserves case, comma and empty-filter matching semantics', () => {
    expect(shouldPrintShader('', 'MatMul')).toBe(false);
    expect(shouldPrintShader('ALL', 'MatMul')).toBe(true);
    expect(shouldPrintShader('MATMUL,conv', 'MatMulPacked')).toBe(true);
    expect(shouldPrintShader('conv', 'MatMulPacked')).toBe(false);
    expect(shouldPrintShader('conv,', 'MatMulPacked')).toBe(true);
    expect(shouldPrintShader(' matmul', 'MatMulPacked')).toBe(false);
  });
  it('keeps fused convolution input names and component widths aligned', () => {
    const info = backend_util.computeConv2DInfo(
        [1, 4, 4, 4], [1, 1, 4, 4], 1, 1, 'same');
    const packed = new Conv2DMMProgram(info, 16, 4, 4, true, 'prelu', true);
    expect(packed.variableNames).toEqual(['x', 'W', 'bias', 'preluActivationWeights']);
    expect(packed.variableComponents).toEqual([4, 4, 4, 4]);
    const plain = new Conv2DMMProgram(info, 16, 4, 4);
    expect(plain.variableNames).toEqual(['x', 'W']);
    expect(plain.variableComponents).toEqual([4, 4]);
  });
});

describe('WebGPU fused convolution and matmul defaults', () => {
  it('selects concrete scalar and vector convolution metadata', () => {
    const vectorInfo = backend_util.computeConv2DInfo(
        [1, 4, 4, 4], [1, 1, 4, 4], 1, 1, 'same');
    const scalarInfo = backend_util.computeConv2DInfo(
        [1, 4, 4, 2], [1, 1, 2, 2], 1, 1, 'same');
    expect(new Conv2DMMProgram(vectorInfo, 16, 4, 4).isVec4).toBe(true);
    expect(new Conv2DMMProgram(scalarInfo, 16, 2, 2).isVec4).toBe(false);
    const vectorGrad = new Conv2DDerInputMMProgram(vectorInfo);
    const scalarGrad = new Conv2DDerInputMMProgram(scalarInfo);
    expect(vectorGrad.isVec4).toBe(true);
    expect(scalarGrad.isVec4).toBe(false);
    expect(vectorGrad.getUserCode()).not.toBe(scalarGrad.getUserCode());
  });

  it('preserves omitted fused convolution operands and zero alpha', () => {
    spyOn(env(), 'getBool').and.callFake(name =>
      name === 'WEBGPU_USE_NAIVE_CONV2D_DEBUG');
    spyOn(env(), 'getNumber').and.returnValue(0);
    const backend = jasmine.createSpyObj<WebGPUBackend>(
        'fused convolution', ['runWebGPUProgram']);
    const x: TensorInfo = {dataId: {}, shape: [1, 4, 4, 2], dtype: 'float32'};
    const filter: TensorInfo = {dataId: {}, shape: [2, 2, 2, 2], dtype: 'float32'};
    const result: TensorInfo = {dataId: {}, shape: x.shape.slice(), dtype: 'float32'};
    const lastDispatch = captureWebGPUDispatch(backend, result);
    const attrs: KernelAttributes<FusedConv2DAttrs> = {
      strides: 1, pad: 'same', dataFormat: 'NHWC', dilations: 1,
      dimRoundingMode: null, activation: 'leakyrelu'
    };
    expect(fusedConv2d({inputs: {x, filter}, backend, attrs})).toBe(result);
    const call = lastDispatch();
    expect(call.program.variableNames).toEqual(['x', 'W']);
    expect(call.inputs).toEqual([x, filter]);
    expect(call.uniforms).toContain({type: 'float32', data: [0]});
    const bias: TensorInfo = {dataId: {}, shape: [2], dtype: 'float32'};
    fusedConv2d({inputs: {x, filter, bias}, backend,
      attrs: {...attrs, leakyreluAlpha: 0.25}});
    const biased = lastDispatch();
    expect(biased.inputs).toEqual([x, filter, bias]);
    expect(biased.uniforms).toContain({type: 'float32', data: [0.25]});
  });

  it('keeps fused matmul defaults and the supplied bias and slope', () => {
    spyOn(env(), 'get').and.returnValue(MatMulProgramType.MatMulReduceProgram);
    const backend = jasmine.createSpyObj<WebGPUBackend>(
        'fused matmul', ['runWebGPUProgram', 'incRef', 'disposeData']);
    const a: TensorInfo = {dataId: {}, shape: [1, 2, 3], dtype: 'float32'};
    const b: TensorInfo = {dataId: {}, shape: [1, 3, 4], dtype: 'float32'};
    const result: TensorInfo = {dataId: {}, shape: [1, 2, 4], dtype: 'float32'};
    const lastDispatch = captureWebGPUDispatch(backend, result);
    const attrs = {transposeA: false, transposeB: false, activation: 'leakyrelu'} as const;
    expect(_fusedMatMul({inputs: {a, b}, backend, attrs})).toEqual(result);
    const call = lastDispatch();
    expect(call.inputs).toEqual([a, b]);
    expect(call.uniforms).toContain({type: 'float32', data: [0]});
    const bias: TensorInfo = {dataId: {}, shape: [4], dtype: 'float32'};
    _fusedMatMul({inputs: {a, b, bias}, backend,
      attrs: {...attrs, leakyreluAlpha: 0.25}});
    const biased = lastDispatch();
    expect(biased.inputs).toEqual([a, b, bias]);
    expect(biased.uniforms).toContain({type: 'float32', data: [0.25]});
  });
});

describe('shared WebGPU pooling update source', () => {
  it('retains average, maximum and indexed maximum output modes', () => {
    const info2 = backend_util.computePool2DInfo([1, 4, 4, 1], 2, 1, 1, 'valid');
    const info3 = backend_util.computePool3DInfo([1, 4, 4, 4, 1], 2, 1, 1, 'valid');
    expect(new Pool2DProgram(info2, 'avg').getUserCode())
        .toContain('resultValue = resultValue + value; count = count + 1.0;');
    expect(new Pool3DProgram(info3, 'avg').getUserCode())
        .toContain('resultValue += value; count += 1.0;');
    expect(new Pool2DProgram(info2, 'max').getUserCode())
        .toContain('resultValue = max(value, resultValue);');
    expect(new Pool3DProgram(info3, 'max').getUserCode())
        .toContain('resultValue = max(value, resultValue);');
    expect(new Pool2DProgram(info2, 'max', true).getUserCode())
        .toContain('maxPosition = wR * uniforms.filterDims.y + wC;');
    expect(new Pool3DProgram(info3, 'max', true, true, true).getUserCode())
        .toContain('maxPosition = (((batch * uniforms.xShape.y + xD) * uniforms.xShape.z + xR) * uniforms.xShape.w + xC) * uniforms.xShape.u + ch;');
    expect(() => new Pool2DProgram(info2, 'avg', true))
        .toThrowError('Cannot compute positions for average pool.');
    expect(() => new Pool3DProgram(info3, 'avg', true))
        .toThrowError('Cannot compute positions for average pool.');
  });
});

describe('WebGPU RGBA channel extraction', () => {
  it('merges the two canvas readbacks without overwriting the other channels', () => {
    const destination = new Uint8ClampedArray(8);
    copyReadbackChannels(new Uint8ClampedArray([1, 2, 3, 255, 4, 5, 6, 255]),
        destination, 'opaque');
    expect(destination).toEqual(new Uint8ClampedArray([3, 2, 1, 0, 6, 5, 4, 0]));
    copyReadbackChannels(new Uint8ClampedArray([0, 0, 0, 7, 0, 0, 0, 0]),
        destination, 'premultiplied');
    expect(destination).toEqual(new Uint8ClampedArray([3, 2, 1, 7, 6, 5, 4, 0]));
    expect(() => copyReadbackChannels(new Uint8ClampedArray(3), destination, 'opaque'))
        .toThrowError(/matching whole-pixel buffers/);
    copyReadbackChannels(new Uint8ClampedArray(0), new Uint8ClampedArray(0), 'opaque');
  });
  it('retains leading channels from each pixel and handles empty input', () => {
    const rgba = new Uint8ClampedArray([1, 2, 3, 4, 5, 6, 7, 8]);
    expect(copyPixelChannels(rgba, 2, 1, 1)).toEqual(new Uint8Array([1, 5]));
    expect(copyPixelChannels(rgba, 2, 1, 2)).toEqual(new Uint8Array([1, 2, 5, 6]));
    expect(copyPixelChannels(rgba, 2, 1, 3)).toEqual(new Uint8Array([1, 2, 3, 5, 6, 7]));
    expect(copyPixelChannels(rgba, 2, 1, 4)).toEqual(new Uint8Array(rgba));
    expect(copyPixelChannels(new Uint8Array(0), 0, 1, 3)).toEqual(new Uint8Array(0));
  });
});


describe('scalar shader snippet defaults', () => {
  it('defaults to scalar unary and binary snippets and preserves vector selection', () => {
    expect(getUnaryOpString(UnaryOpType.ELU))
        .toBe(getUnaryOpString(UnaryOpType.ELU, false));
    expect(getUnaryOpString(UnaryOpType.ELU, true))
        .not.toBe(getUnaryOpString(UnaryOpType.ELU, false));
    expect(getBinaryOpString(BinaryOpType.MOD))
        .toBe(getBinaryOpString(BinaryOpType.MOD, false));
    expect(getBinaryOpString(BinaryOpType.MOD, true))
        .not.toBe(getBinaryOpString(BinaryOpType.MOD, false));
  });
});


describe('WebGPU attribute-only kernel registrations', () => {
  it('retains the original creation functions as registry callbacks', () => {
    expect(fillConfig.kernelFunc).toBe(gpuFill);
    expect(linSpaceConfig.kernelFunc).toBe(gpuLinSpace);
    expect(rangeConfig.kernelFunc).toBe(gpuRange);
  });
});


describe('shared fused shader bindings and required metadata', () => {
  it('keeps bias and prelu bindings ordered and independent across programs', () => {
    const input: TensorInfo = {dataId: {}, dtype: 'float32', shape: [1]};
    const info = backend_util.computeConv2DInfo(
        [1, 4, 4, 4], [1, 1, 4, 4], 1, 1, 'same');
    const fused = [
      new MatMulPackedProgram([1, 8, 4], [1, 8, 8], false, false, input, 'prelu', input),
      new MatMulReduceProgram([1, 8, 8], false, false, input, 'prelu', input),
      new MatMulSmallOutputSizeProgram([1, 8, 4], [1, 4, 8], [1, 8, 8], false, false, input, 'prelu', input),
      new Conv2DNaiveProgram(info, true, 'prelu', true),
      new Conv2DMMProgram(info, 16, 4, 4, true, 'prelu', true)
    ];
    for (const program of fused) {
      expect(program.variableNames.slice(2)).toEqual(['bias', 'preluActivationWeights']);
      expect(program.addBias).toBe(true);
      expect(program.activation).toBe('prelu');
      expect(program.hasPreluActivationWeights).toBe(true);
      expect(program.getUserCode()).toContain('getPreluActivationWeightsByOutputCoords');
    }
    const plain = new MatMulReduceProgram([1, 8, 8]);
    expect(plain.variableNames).toEqual(['A', 'B']);
    expect(plain.addBias).toBe(false);
    expect(plain.activation).toBeNull();
    expect(plain.hasPreluActivationWeights).toBe(false);
    shaderEntry(fused, 0).variableNames.push('extra');
    expect(shaderEntry(fused, 1).variableNames).toEqual(['A', 'B', 'bias', 'preluActivationWeights']);
  });
  it('preserves scalar addN and gather/slice shader coordinates', () => {
    expect(new AddNPackedProgram([[], []]).dispatch).toEqual([1, 1, 1]);
    expect(() => new AddNPackedProgram([])).toThrowError(/Missing shader entry/);
    const gather = new GatherProgram([1, 2, 3, 4], [1, 2, 5, 4]);
    expect(gather.getUserCode()).toContain('getA(resRC.x,resRC.y,indexZ,resRC.w)');
    expect(() => new GatherProgram([1, 2, 3, 4, 5], [1, 2, 5, 4]).getUserCode())
        .toThrowError(/Missing shader entry/);
    expect(new SliceProgram([0, 1], [2, 3]).getUserCode())
        .toContain('sourceLoc.y = uniforms.start.y + coords.y;');
  });
});


describe('WebGPU compilation cache snapshots', () => {
  it('handles empty and already resolved caches without replacing their entries', async () => {
    await completePipelineCache({});
    const pipeline = jasmine.createSpyObj<GPUComputePipeline>('pipeline', ['getBindGroupLayout']);
    const cache = {pipeline};
    await completePipelineCache(cache);
    expect(cache.pipeline).toBe(pipeline);
  });
  it('does not misassociate compiled pipelines with newer cache entries', async () => {
    const first = jasmine.createSpyObj<GPUComputePipeline>('first', ['getBindGroupLayout']);
    const second = jasmine.createSpyObj<GPUComputePipeline>('second', ['getBindGroupLayout']);
    let finish: (pipeline: GPUComputePipeline) => void;
    const pending = new Promise<GPUComputePipeline>(resolve => {finish = resolve;});
    const cache: Record<string, GPUComputePipeline|Promise<GPUComputePipeline>> =
        {first: pending, removed: pending, replaced: pending};
    const completion = completePipelineCache(cache);
    const next = Promise.resolve(second);
    cache.added = next;
    cache.replaced = next;
    delete cache.removed;
    finish(first);
    await completion;
    expect(test_util.requiredTestEntry(cache, 'first')).toBe(first);
    expect(cache.added).toBe(next);
    expect(cache.replaced).toBe(next);
    expect(Object.keys(cache)).toEqual(['first', 'replaced', 'added']);
    await completePipelineCache(cache);
    expect(test_util.requiredTestEntry(cache, 'added')).toBe(second);
    expect(test_util.requiredTestEntry(cache, 'replaced')).toBe(second);
  });

  it('preserves compilation errors and describes non-Error failures', async () => {
    for (const reason of [new Error('compile failed'), null]) {
      const failed = Promise.reject(reason);
      const cache = {failed, ready: Promise.resolve(
        jasmine.createSpyObj<GPUComputePipeline>('ready', ['getBindGroupLayout']))};
      const ready = cache.ready;
      // CG305: The Jasmine rejection assertion checks the exact pipeline-cache failure.
      //@cg-expect-error
      await expectAsync(completePipelineCache(cache))
          .toBeRejectedWithError(reason == null ? 'null' : 'compile failed');
      expect(cache.failed).toBe(failed);
      expect(cache.ready).toBe(ready);
    }
  });
});

describe('WebGPU forward resize dispatch', () => {
  it('keeps alignment offsets, half-pixel sampling and output dtype distinct', () => {
    const images: TensorInfo = {dataId: {}, dtype: 'int32', shape: [1, 2, 3, 1]};
    const size: [number, number] = [4, 1];
    const runWebGPUProgram = jasmine.createSpy('runWebGPUProgram').and.returnValue(images);
    const backend = {runWebGPUProgram};
    const aligned = {size, alignCorners: true, halfPixelCenters: false};
    expect(dispatchResize({inputs: {images}, backend, attrs: aligned}, 'nearest')).toBe(images);
    // CG305: The Jasmine spy records arbitrary arguments; the nearest resize dispatch is checked below.
    //@cg-expect-error
    const nearest = runWebGPUProgram.calls.mostRecent().args;
    // CG305: The first nearest resize spy argument must be an instance of its expected program class.
    //@cg-expect-error
    expect(nearest[0] instanceof ResizeNearestNeighborProgram).toBe(true);
    // CG305: The remaining nearest resize arguments are asserted as the exact ordered tuple.
    //@cg-expect-error
    expect(nearest.slice(1)).toEqual([[images], 'int32', [
      {type: 'float32', data: [1, 0]}, {type: 'float32', data: [0.5]}]]);
    const centred = {size, alignCorners: false, halfPixelCenters: true};
    expect(dispatchResize({inputs: {images}, backend, attrs: centred}, 'bilinear')).toBe(images);
    // CG305: The Jasmine spy records arbitrary arguments; bilinear resize dispatch is checked below.
    //@cg-expect-error
    const bilinear = runWebGPUProgram.calls.mostRecent().args;
    // CG305: The first bilinear resize spy argument must be an instance of its expected program class.
    //@cg-expect-error
    expect(bilinear[0] instanceof ResizeBilinearProgram).toBe(true);
    // CG305: The remaining bilinear resize arguments are asserted as the exact ordered tuple.
    //@cg-expect-error
    expect(bilinear.slice(1)).toEqual([[images], 'float32', [
      {type: 'float32', data: [0, 0]}, {type: 'float32', data: [0.5]}]]);
  });
});

describe('optional WebGPU dispatch axes', () => {
  it('retains absent axes and supplied empty axes as distinct inputs', () => {
    expect(computeDispatch({x: [0]}, [8], [2, 2, 2])).toEqual([4, 1, 1]);
    expect(computeDispatch({x: [0], y: [], z: []}, [8], [2, 2, 2])).toEqual([4, 1, 1]);
    expect(computeDispatch({x: [0], y: [1], z: [2]}, [8, 6, 4],
        [2, 2, 2])).toEqual([4, 3, 2]);
  });
  it('requires Y only on the non-vectorised Conv2D paths', () => {
    expect(computeWorkgroupSizeForConv2d({x: [0]}, [8], true)).toEqual([8, 8, 1]);
    expect(computeWorkPerThreadForConv2d({x: [0]}, [8], true)).toEqual([4, 4, 1]);
    expect(() => computeWorkgroupSizeForConv2d({x: [0]}, [8])).toThrowError(/requires a y axis/);
    expect(() => computeWorkPerThreadForConv2d({x: [0]}, [8])).toThrowError(/requires a y axis/);
  });
});


describe('WebGPU ordered kernel attribute boundary', () => {
  it('reports missing attributes before invoking backend storage', () => {
    const backend = jasmine.createSpyObj<WebGPUBackend>('ordered backend', ['readSync']);
    expect(Reflect.setPrototypeOf(backend, WebGPUBackend.prototype)).toBeTrue();
    expect(() => concat({inputs: {}, backend}))
        .toThrowError('Concat requires a number axis attribute.');
    expect(() => pack({inputs: {}, backend}))
        .toThrowError('Pack requires a number axis attribute.');
    expect(() => einsum({inputs: {}, backend}))
        .toThrowError('Einsum requires a string equation attribute.');
    expect(backend.readSync).not.toHaveBeenCalled();
  });
});


describe('WebGPU resource pool reuse', () => {
  it('reuses buffers in LIFO order, respects no-reuse and balances allocation counters', () => {
    const usage = 128;
    const buffer = (name: string) => jasmine.createSpyObj<GPUBuffer>(
        name, ['destroy'], {size: 16, usage});
    const a = buffer('a');
    const b = buffer('b');
    const c = buffer('c');
    const device = jasmine.createSpyObj<GPUDevice>('device', ['createBuffer']);
    device.createBuffer.and.returnValues(a, b, c);
    const manager = new BufferManager(device);
    expect(manager.acquireBuffer(16, usage)).toBe(a);
    expect(manager.acquireBuffer(16, usage)).toBe(b);
    manager.releaseBuffer(a);
    manager.releaseBuffer(b);
    expect(manager.getNumFreeBuffers()).toBe(2);
    expect(manager.numBytesUsed).toBe(0);
    expect(manager.numBytesAllocated).toBe(32);
    expect(manager.acquireBuffer(16, usage, true, false)).toBe(c);
    expect(device.createBuffer).toHaveBeenCalledWith({size: 16, usage, mappedAtCreation: true});
    expect(manager.acquireBuffer(16, usage)).toBe(b);
    expect(manager.acquireBuffer(16, usage)).toBe(a);
    expect(manager.getNumFreeBuffers()).toBe(0);
    expect(manager.numBytesUsed).toBe(48);
    manager.releaseBuffer(c, false);
    expect(c.destroy).toHaveBeenCalledTimes(1);
    expect(manager.numBytesAllocated).toBe(32);
    manager.releaseBuffer(b);
    manager.dispose();
    manager.dispose();
    expect(a.destroy).toHaveBeenCalledTimes(1);
    expect(b.destroy).toHaveBeenCalledTimes(1);
    expect(c.destroy).toHaveBeenCalledTimes(1);
    expect(manager.numBytesAllocated).toBe(0);
    expect(manager.numBytesUsed).toBe(0);
    expect(manager.getNumUsedBuffers()).toBe(0);
  });

  it('reuses textures in FIFO order and retains per-format accounting and destruction', () => {
    const usage = 4;
    const format: GPUTextureFormat = 'rgba8unorm';
    const texture = (name: string) => jasmine.createSpyObj<GPUTexture>(
        name, ['destroy'], {width: 2, height: 3, usage, format});
    const a = texture('a');
    const b = texture('b');
    const c = texture('c');
    const device = jasmine.createSpyObj<GPUDevice>('device', ['createTexture']);
    device.createTexture.and.returnValues(a, b, c);
    const manager = new TextureManager(device);
    expect(manager.acquireTexture(2, 3, format, usage)).toBe(a);
    expect(manager.acquireTexture(2, 3, format, usage)).toBe(b);
    manager.releaseTexture(a);
    manager.releaseTexture(b);
    expect(manager.numBytesAllocated).toBe(192);
    expect(manager.numBytesUsed).toBe(0);
    expect(manager.acquireTexture(2, 3, format, usage)).toBe(a);
    expect(manager.acquireTexture(2, 3, format, usage)).toBe(b);
    expect(manager.acquireTexture(2, 3, format, usage)).toBe(c);
    expect(manager.getNumFreeTextures()).toBe(0);
    expect(manager.numBytesUsed).toBe(288);
    expect(device.createTexture.calls.count()).toBe(3);
    expect(() => manager.acquireTexture(2, 3, 'r32float', usage)).toThrowError(/not supported/);
    manager.releaseTexture(a);
    manager.dispose();
    manager.dispose();
    for (const t of [a, b, c]) {
      expect(t.destroy).toHaveBeenCalledTimes(1);
    }
    expect(manager.numBytesUsed).toBe(0);
    expect(manager.numBytesAllocated).toBe(0);
    expect(manager.getNumUsedTextures()).toBe(0);
  });
});

describe('WebGPU dispatch layout and entry point contracts', () => {
  it('retains flat and vector axes without adding absent axis properties', () => {
    const vector = backend_util.computeConv2DInfo(
        [1, 4, 4, 4], [1, 1, 4, 4], 1, 1, 'same');
    const scalar = backend_util.computeConv2DInfo(
        [1, 4, 4, 2], [1, 1, 2, 2], 1, 1, 'same');
    const depthInfo = backend_util.computeConv2DInfo(
        [1, 4, 4, 2], [1, 1, 2, 1], 1, 1, 'same', null, true);
    const scalarProgram = new Conv2DDerInputProgram(scalar);
    const vectorProgram = new Conv2DDerInputProgram(vector);
    expect(scalarProgram.dispatchLayout).toEqual({x: [0, 1, 2, 3]});
    expect(vectorProgram.dispatchLayout).toEqual({x: [3], y: [2], z: [0, 1]});
    expect(scalarProgram.dispatch).toEqual([1, 1, 1]);
    expect(vectorProgram.dispatch).toEqual([1, 1, 1]);
    const depth = new DepthwiseConv2DProgram(depthInfo);
    expect(depth.outputShape).toBe(depthInfo.outShape);
    expect(depth.dispatchLayout).toEqual({x: [0, 1, 2, 3]});
    expect(depth.dispatch).toEqual([1, 1, 1]);
    const batch = new BatchNormProgram(scalar.inShape, [2], [2], null, null);
    expect(batch.dispatchLayout).toEqual({x: [0, 1, 2, 3]});
    for (const p of [scalarProgram, depth, batch]) {
      expect(Object.keys(p.dispatchLayout)).toEqual(['x']);
    }
  });

  it('preserves entry point interpolation including empty and missing indices', () => {
    expect(getMainHeaderString()).toContain('fn main()');
    expect(getMainHeaderString('index')).toContain('fn main(index : i32)');
    expect(getMainHeaderString('')).toContain('fn main( : i32)');
    const missing: [string] = ['index'];
    Reflect.deleteProperty(missing, '0');
    expect(getMainHeaderString(...missing)).toContain('fn main(undefined : i32)');
  });
});

describe('WebGPU required kernel attribute dispatch', () => {
  it('preserves batchnorm operand order and explicit epsilon', () => {
    const backend = jasmine.createSpyObj<WebGPUBackend>(
        'batchnorm backend', ['runWebGPUProgram']);
    const x: TensorInfo = {dataId: {}, shape: [1, 2, 2, 2], dtype: 'float32'};
    const mean: TensorInfo = {dataId: {}, shape: [2], dtype: 'float32'};
    const variance: TensorInfo = {dataId: {}, shape: [2], dtype: 'float32'};
    const scale: TensorInfo = {dataId: {}, shape: [2], dtype: 'float32'};
    const offset: TensorInfo = {dataId: {}, shape: [2], dtype: 'float32'};
    backend.runWebGPUProgram.and.callFake((program, inputs, dtype, uniforms: {type: string, data: number[]}[]) => {
    if (uniforms == null) {
      throw new Error('Expected explicit program uniforms.');
    }
      expect(program instanceof BatchNormProgram).toBeTrue();
      expect(inputs).toEqual([x, mean, variance, offset, scale]);
      expect(dtype).toBe('float32');
      expect(uniforms).toEqual([{type: 'float32', data: [0]}]);
      return x;
    });
    expect(fusedBatchNormConfig.kernelFunc({
      inputs: {x, mean, variance, offset, scale}, backend,
      attrs: {varianceEpsilon: 0}
    })).toBe(x);
    expect(backend.runWebGPUProgram).toHaveBeenCalledTimes(1);
  });

  it('retains mirror padding axis order and dtype', () => {
    const backend = jasmine.createSpyObj<WebGPUBackend>(
        'mirror pad backend', ['runWebGPUProgram']);
    const x: TensorInfo = {dataId: {}, shape: [3, 4], dtype: 'int32'};
    const result: TensorInfo = {dataId: {}, shape: [4, 7], dtype: 'int32'};
    backend.runWebGPUProgram.and.callFake((program, inputs, dtype, uniforms: {type: string, data: number[]}[]) => {
    if (uniforms == null) {
      throw new Error('Expected explicit program uniforms.');
    }
      expect(program instanceof MirrorPadProgram).toBeTrue();
      expect(program.outputShape).toEqual(result.shape);
      expect(inputs).toEqual([x]);
      expect(dtype).toBe('int32');
      expect(uniforms).toEqual([
        {type: 'int32', data: [1, 0]}, {type: 'int32', data: [1, 2]}
      ]);
      return result;
    });
    expect(mirrorPadConfig.kernelFunc({
      inputs: {x}, backend, attrs: {paddings: [[1, 0], [1, 2]], mode: 'reflect'}
    })).toBe(result);
    expect(backend.runWebGPUProgram).toHaveBeenCalledTimes(1);
  });
});


describe('WebGPU resource and timestamp contracts', () => {
  it('rejects missing buffer storage before using GPU globals', () => {
    expect(() => requireGPUBuffer({})).toThrowError('Tensor has no GPU resource.');
  });

  it('subtracts bigint timestamps before converting and rejects missing entries', () => {
    expect(gpuTimestampMilliseconds(new BigUint64Array([BigInt('0'), BigInt('0')]))).toBe(0);
    expect(gpuTimestampMilliseconds(
        new BigUint64Array([BigInt('9007199254740993'), BigInt('9007199255740994')])))
        .toBe(1.000001);
    expect(gpuTimestampMilliseconds(new BigUint64Array([BigInt('2000000'), BigInt('1000000')])))
        .toBe(-1);
    expect(() => gpuTimestampMilliseconds(new BigUint64Array([])))
        .toThrowError('Missing GPU start timestamp.');
    expect(() => gpuTimestampMilliseconds(new BigUint64Array([BigInt('0')])))
        .toThrowError('Missing GPU end timestamp.');
  });
});

describe('WebGPU draw and depthwise defaults', () => {
  it('retains Draw alpha truthiness and the provided nonzero alpha', () => {
    expect(drawAlpha({})).toBe(1);
    expect(drawAlpha({options: {}})).toBe(1);
    expect(drawAlpha({options: {imageOptions: {alpha: 0}}})).toBe(1);
    expect(drawAlpha({options: {imageOptions: {alpha: NaN}}})).toBe(1);
    expect(drawAlpha({options: {imageOptions: {alpha: 0.25}}})).toBe(0.25);
  });

  it('decodes named Draw attributes and rejects array-shaped options', () => {
    expect(registeredDrawAlpha({})).toBe(1);
    expect(registeredDrawAlpha({options: [0.25]})).toBe(1);
    expect(registeredDrawAlpha({options: {imageOptions: [0.25]}})).toBe(1);
    expect(registeredDrawAlpha({options: {imageOptions: {alpha: 0}}})).toBe(1);
    expect(registeredDrawAlpha({options: {imageOptions: {alpha: NaN}}})).toBe(1);
    expect(registeredDrawAlpha({options: {imageOptions: {alpha: 0.25}}})).toBe(0.25);
  });

  it('preserves missing, zero and nonzero depthwise leaky slopes and optional inputs', () => {
    const backend = jasmine.createSpyObj<WebGPUBackend>(
        'depthwise backend', ['runWebGPUProgram']);
    const x: TensorInfo = {dataId: {}, shape: [1, 3, 3, 1], dtype: 'float32'};
    const filter: TensorInfo = {dataId: {}, shape: [1, 1, 1, 1], dtype: 'float32'};
    const bias: TensorInfo = {dataId: {}, shape: [1], dtype: 'float32'};
    const result: TensorInfo = {dataId: {}, shape: x.shape, dtype: 'float32'};
    const lastDispatch = captureWebGPUDispatch(backend, result);
    const attrs = {strides: 1, pad: 'same' as const, dataFormat: 'NHWC' as const,
      dilations: 1, dimRoundingMode: 'floor' as const, activation: 'leakyrelu' as const};
    expect(fusedDepthwiseConv2D({inputs: {x, filter}, backend, attrs})).toBe(result);
    const omitted = lastDispatch();
    expect(omitted.inputs).toEqual([x, filter]);
    expect(omitted.uniforms).toContain({type: 'float32', data: [NaN]});
    fusedDepthwiseConv2D({inputs: {x, filter, bias}, backend,
      attrs: {...attrs, leakyreluAlpha: 0}});
    const zero = lastDispatch();
    expect(zero.inputs).toEqual([x, filter, bias]);
    expect(zero.uniforms).toContain({type: 'float32', data: [0]});
    fusedDepthwiseConv2D({inputs: {x, filter}, backend,
      attrs: {...attrs, leakyreluAlpha: 0.25}});
    expect(lastDispatch().uniforms)
        .toContain({type: 'float32', data: [0.25]});
  });
});
