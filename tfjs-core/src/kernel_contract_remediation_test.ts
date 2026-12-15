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
// Standalone Jasmine specs need the same platform registration as core.
import './base_side_effects';

import {BackendTimer, BackendTimingInfo, KernelBackend} from './backends/backend';
import {runBitonicTopKIndices, finishTopK, computeConcatMatrices, reshapeConcatInputs2D, concatComplexTensorInfos, runNmsV3Kernel, runNmsV4Kernel, runNmsV5Kernel, binaryInputPair, binaryInputValues, packTensorInfos, concatGpuTensorInfos, bufferFromBackendValues, isUnencodedStringStorage, fromStringArrayToUint8} from './backends/backend_util';
import {IOHandler, ModelArtifacts, WeightsManifestEntry} from './io/types';
import {FloorDiv, Mod, RealDiv, AvgPool, AvgPool3D, Cast, MaxPool, MaxPool3D, Add, SplitV, ArgMax, ArgMin, Dilation2DBackpropFilter, Dilation2DBackpropInput, EluGrad, Max, MaxAttrs, Reshape, ResizeBilinearGrad, ResizeNearestNeighborGrad, Slice, Sum} from './kernel_names';
import {add, Engine, ENGINE, getOrMakeEngine} from './engine';
import {split} from './ops/split';
import {op} from './ops/operation';
import {addN} from './ops/add_n';
import {concat} from './ops/concat';
import {stack} from './ops/stack';
import {einsum} from './ops/einsum';
import {reverse} from './ops/reverse';
import {slice} from './ops/slice';
import {raggedGather} from './ops/ragged_gather';
import {Environment, getQueryParams} from './environment';
import {reduceBroadcastGradient, sumBroadcastGradient, savedBroadcastOperands} from './gradients/broadcast_grad_util';
import {getKernelsForBackend, GradConfig, KernelAttributes, KernelConfig, KernelFunc, NamedAttrMap, NamedTensorInfoMap, orderedKernelArgs, registerKernel, requireKernelNumber, requireKernelNumberArray, requireKernelStringArray, requireKernelTensor, requireKernelTensorList, requireMirrorPadAttributes, requireOrderedKernelInputs, requireRotateAttributes, unregisterKernel} from './kernel_registry';
import {greaterEqualGradConfig} from './gradients/GreaterEqual_grad';
import {tileGradConfig} from './gradients/Tile_grad';
import {cumsumGradConfig} from './gradients/Cumsum_grad';
import {avgPool3DGradConfig} from './gradients/AvgPool3D_grad';
import {maxPool3DGradConfig} from './gradients/MaxPool3D_grad';
import {conv2DBackpropInputGradConfig} from './gradients/Conv2DBackpropInput_grad';
import {depthwiseConv2dNativeGradConfig} from './gradients/DepthwiseConv2dNative_grad';
import {conv1d} from './ops/conv1d';
import {conv2d} from './ops/conv2d';
import {conv2dTranspose} from './ops/conv2d_transpose';
import {conv2DBackpropInput} from './ops/conv2d_backprop_input';
import {conv2DBackpropFilter} from './ops/conv2d_backprop_filter';
import {depthwiseConv2dNativeBackpropInput} from './ops/dw_conv2d_input_grad';
import {depthwiseConv2dNativeBackpropFilter} from './ops/dw_conv2d_filter_grad';
import {avgPool3dGrad} from './ops/avg_pool_3d_grad';
import {maxPool3dGrad} from './ops/max_pool_3d_grad';
import {maxPoolGrad} from './ops/max_pool_grad';
import {batchNorm4d} from './ops/batchnorm4d';
import {argMaxGradConfig} from './gradients/ArgMax_grad';
import {dilation2dGradConfig} from './gradients/Dilation2D_grad';
import {eluGradConfig} from './gradients/Elu_grad';
import {resizeBilinearGradConfig} from './gradients/ResizeBilinear_grad';
import {resizeNearestNeighborGradConfig} from './gradients/ResizeNearestNeighbor_grad';
import {padV2GradConfig} from './gradients/PadV2_grad';
import {mirrorPadGradConfig} from './gradients/MirrorPad_grad';
import {paddingSliceGradient} from './gradients/pad_grad_util';
import {argMinGradConfig} from './gradients/ArgMin_grad';
import {getShapeForBatchMatMul} from './ops/conv_util';
import {maximumGradConfig} from './gradients/Maximum_grad';
import {Tensor} from './tensor';
import {checkComputationForErrors, Logger, Profiler} from './profiler';
import {getTensorsInContainer} from './tensor_util';
import {backpropagateGradients, getFilteredNodesXToY, NamedGradientMap, TapeNode} from './tape';
import {getFloat16Decoder} from './io/io_utils';
import {TensorInfo} from './tensor_info';
import {complexComponentViews, requiredComplexParts, retainComplexComponent, retainTensorInfo} from './backends/complex_util';
import {Rank} from './types';
import {validateUpdateShape} from './ops/scatter_nd_util';
import {sparseReshape} from './ops/sparse/sparse_reshape';
import {floorDiv} from './ops/floorDiv';
import {mod} from './ops/mod';
import {div} from './ops/div';
import {avgPool} from './ops/avg_pool';
import {maxPool} from './ops/max_pool';
import {avgPool3d} from './ops/avg_pool_3d';
import {maxPool3d} from './ops/max_pool_3d';
import {maxPoolWithArgmax} from './ops/max_pool_with_argmax';
import {NamedTensorMap, TensorContainerObject} from './tensor_types';
import {gradientAt, gradientNames} from './optimizers/optimizer';
import {requiredTestElement, requiredTestEntry, requiredTestErrorMessage, testFailureDescription, requiredTestProperty} from './test_util';

describe('kernel signature and saved-tensor contracts', () => {
  it('validates ordered kernel attributes before input shape', () => {
    const value: TensorInfo = {dataId: {}, shape: [2], dtype: 'float32'};
    const inputs = [value];
    expect(orderedKernelArgs(inputs, {axis: -1}, 'Concat')).toEqual({inputs, axis: -1});
    expect(orderedKernelArgs(inputs, {axis: 0}, 'Pack').inputs).toBe(inputs);
    expect(orderedKernelArgs(inputs, {equation: 'ij->ji'}, 'Einsum')).toEqual(
        {inputs, equation: 'ij->ji'});
    expect(() => orderedKernelArgs({}, {axis: '0'}, 'Pack'))
        .toThrowError('Pack requires a number axis attribute.');
    expect(() => orderedKernelArgs({}, {equation: 3}, 'Einsum'))
        .toThrowError('Einsum requires a string equation attribute.');
    expect(() => orderedKernelArgs({}, null, 'Concat'))
        .toThrowError('Concat requires a number axis attribute.');
    expect(() => orderedKernelArgs({}, null, 'Pack'))
        .toThrowError('Pack requires a number axis attribute.');
    expect(() => orderedKernelArgs({}, null, 'Einsum'))
        .toThrowError('Einsum requires a string equation attribute.');
    expect(() => orderedKernelArgs({}, {axis: 0}, 'Concat'))
        .toThrowError('Ordered kernel inputs must be an array.');
  });

  it('preserves ordered input identity and rejects a named map', () => {
    const a: TensorInfo = {dataId: {}, shape: [2], dtype: 'float32'};
    const b: TensorInfo = {dataId: {}, shape: [0], dtype: 'int32'};
    const inputs = [b, a, b];
    expect(requireOrderedKernelInputs(inputs)).toBe(inputs);
    expect(requireOrderedKernelInputs(inputs)).toEqual([b, a, b]);
    const empty: TensorInfo[] = [];
    expect(requireOrderedKernelInputs(empty)).toBe(empty);
    expect(() => requireOrderedKernelInputs({x: a})).toThrowError(
        'Ordered kernel inputs must be an array.');
  });

  it('registers a structurally typed attribute contract without erasure', () => {
    const input: TensorInfo = {dataId: {}, shape: [2], dtype: 'float32'};
    const attrs: KernelAttributes<MaxAttrs> = {reductionIndices: [0], keepDims: false};
    const kernel = (params: {
      inputs: Record<'x', TensorInfo>, backend: {},
      attrs: KernelAttributes<MaxAttrs>
    }): TensorInfo => {
      expect(params.inputs.x).toBe(input);
      expect(params.attrs).toBe(attrs);
      return params.inputs.x;
    };
    const config: KernelConfig = {
      kernelName: Max, backendName: 'test', kernelFunc: kernel
    };
    const registered: KernelFunc = config.kernelFunc;
    expect(registered({inputs: {x: input}, backend: {}, attrs}))
        .toBe(input);
    expect(config.kernelFunc).toBe(kernel);
  });

  it('keeps optional attributes and multiple outputs without a wrapper', () => {
    interface DispatchAttrs {
      axis: number;
      // CG305: The dispatch fixture can omit keepDims to test the default.
      //@cg-expect-error
      keepDims?: boolean;
    }
    const input: TensorInfo = {dataId: {}, shape: [2], dtype: 'float32'};
    const outputs: TensorInfo[] = [input, input];
    const attrs: KernelAttributes<DispatchAttrs> = {axis: 0};
    const kernel = (params: {
      inputs: Record<'x', TensorInfo>, backend: {},
      attrs: KernelAttributes<DispatchAttrs>
    }): TensorInfo[] => {
      expect(params.inputs.x).toBe(input);
      expect(params.attrs).toBe(attrs);
      expect('keepDims' in params.attrs).toBeFalse();
      return outputs;
    };
    const config: KernelConfig = {
      kernelName: 'OptionalDispatchTest', backendName: 'test',
      kernelFunc: kernel
    };
    expect(config.kernelFunc).toBe(kernel);
    expect(config.kernelFunc({inputs: {x: input}, backend: {}, attrs}))
        .toBe(outputs);
  });

  it('preserves nested attributes and optional input identity at dispatch', () => {
    interface NestedAttrs {
      paddings: number[][];
      // CG305: The dispatch fixture can omit its axis to test default selection.
      //@cg-expect-error
      axis?: number;
    }
    const input: TensorInfo = {dataId: {}, shape: [2], dtype: 'float32'};
    const inputs = {x: input};
    const attrs: KernelAttributes<NestedAttrs> = {paddings: [[1, 2]]};
    const backend = {result: input};
    const config: KernelConfig = {
      kernelName: 'NestedDispatchTest', backendName: 'test',
      kernelFunc: (args: {
        // CG305: The fused input fixture can omit bias.
        //@cg-expect-error
        inputs: {x: TensorInfo, bias?: TensorInfo},
        backend: {result: TensorInfo},
        attrs: KernelAttributes<NestedAttrs>
      }) => {
        expect(args.inputs).toBe(inputs);
        expect('bias' in args.inputs).toBeFalse();
        expect(args.backend).toBe(backend);
        expect(args.attrs).toBe(attrs);
        expect(args.attrs.paddings).toEqual([[1, 2]]);
        expect('axis' in args.attrs).toBeFalse();
        return args.backend.result;
      }
    };
    expect(config.kernelFunc({inputs, backend, attrs})).toBe(input);
  });

  it('retains typed gradient attributes at the registry boundary', () => {
    interface GradientAttrs {
      axis: number;
      // CG305: The dispatch fixture can omit keepDims.
      //@cg-expect-error
      keepDims?: boolean;
    }
    const x = new Tensor<Rank.R1>([2], 'float32', {}, 14);
    const attrs: KernelAttributes<GradientAttrs> = {axis: 0};
    const config: GradConfig = {
      kernelName: 'TypedGradientTest',
      gradFunc: (dy: Tensor, saved: Tensor[], params: KernelAttributes<GradientAttrs>) => {
        expect(params).toBe(attrs);
        expect(params.axis).toBe(0);
        expect('keepDims' in params).toBeFalse();
        expect(saved).toEqual([x]);
        return {x: () => dy};
      }
    };
    expect(Object.keys(config.gradFunc(x, [x], attrs))).toEqual(['x']);
  });

  it('rejects missing or surplus saved tensors before gradient dispatch', () => {
    const tensor = new Tensor<Rank.R1>([1], 'float32', {}, 0);
    expect(() => maximumGradConfig.gradFunc(tensor, [tensor], {}))
        .toThrowError('Expected an array with exactly 2 elements.');
    expect(() => maximumGradConfig.gradFunc(tensor, [tensor, tensor, tensor], {}))
        .toThrowError('Expected an array with exactly 2 elements.');
    const result = maximumGradConfig.gradFunc(tensor, [tensor, tensor], {});
    expect(Object.keys(result)).toEqual(['a', 'b']);
  });
});

describe('shared backend and extrema contracts', () => {
  it('fuses only spatial dimensions of convolution broadcast operands', () => {
    expect(getShapeForBatchMatMul([2, 3, 4, 5], true)).toEqual([2, 12, 5]);
    expect(getShapeForBatchMatMul([2, 5, 3, 4], false)).toEqual([2, 5, 12]);
    expect(getShapeForBatchMatMul([5], false)).toEqual([5, 1]);
    expect(getShapeForBatchMatMul([5], true)).toBeNull();
    expect(getShapeForBatchMatMul([1], false)).toBeNull();
    expect(getShapeForBatchMatMul([3, 4], false)).toBeNull();
  });

  it('preserves independent extrema registrations and saved-input checks', () => {
    const x = new Tensor<Rank.R1>([2], 'float32', {}, 1);
    expect(argMinGradConfig.kernelName).toBe(ArgMin);
    expect(argMaxGradConfig.kernelName).toBe(ArgMax);
    expect(requiredTestProperty(argMinGradConfig, 'inputsToSave')).toEqual(['x']);
    expect(requiredTestProperty(argMaxGradConfig, 'inputsToSave')).toEqual(['x']);
    expect(argMinGradConfig.gradFunc).toBe(argMaxGradConfig.gradFunc);
    expect(() => argMinGradConfig.gradFunc(x, [], {})).toThrowError();
    expect(Object.keys(argMaxGradConfig.gradFunc(x, [x], {}))).toEqual(['x']);
  });
});

describe('shared broadcast gradient reduction', () => {
  it('retains identity without a broadcast reduction', () => {
    const gradient = new Tensor<Rank.R1>([2], 'float32', {}, 10);
    const dispatch = spyOn(ENGINE, 'runKernel');
    expect(sumBroadcastGradient(gradient, [2], [2])).toBe(gradient);
    expect(reduceBroadcastGradient(gradient, [2], [2])).toBe(gradient);
    expect(dispatch).not.toHaveBeenCalled();
  });

  it('sums broadcast axes and restores only the requested shape', () => {
    const gradient = new Tensor<Rank.R2>([3, 2], 'float32', {}, 11);
    const reduced = new Tensor<Rank.R1>([2], 'float32', {}, 12);
    const restored = new Tensor<Rank.R2>([1, 2], 'float32', {}, 13);
    spyOn(ENGINE, 'startScope');
    spyOn(ENGINE, 'endScope');
    const dispatch = spyOn(ENGINE, 'runKernel').and.returnValues(reduced, reduced, restored);
    expect(sumBroadcastGradient(gradient, [1, 2], [3, 2])).toBe(reduced);
    expect(reduceBroadcastGradient(gradient, [1, 2], [3, 2])).toBe(restored);
    // CG305: Jasmine dispatch spies record arbitrary argument tuples; the assertion compares the complete list.
    //@cg-expect-error
    expect(dispatch.calls.allArgs()).toEqual([
      [Sum, {x: gradient}, {axis: [0], keepDims: false}],
      [Sum, {x: gradient}, {axis: [0], keepDims: false}],
      [Reshape, {x: reduced}, {shape: [1, 2]}]
    ]);
  });
});

describe('named multi-output kernel contracts', () => {
  it('retains sparse output names, identity and named map compatibility', () => {
    const indices = new Tensor<Rank.R2>([1, 2], 'int32', {}, 30);
    const shape = new Tensor<Rank.R1>([2], 'int32', {}, 31);
    const reshapedIndices = new Tensor<Rank.R2>([1, 1], 'int32', {}, 32);
    const reshapedShape = new Tensor<Rank.R1>([1], 'int32', {}, 33);
    spyOn(ENGINE, 'startScope');
    spyOn(ENGINE, 'endScope');
    spyOn(ENGINE, 'runKernel').and.returnValue([reshapedIndices, reshapedShape]);
    const result = sparseReshape(indices, shape, shape);
    const map: NamedTensorMap = result;
    expect(Object.keys(map)).toEqual(['outputIndices', 'outputShape']);
    expect(result.outputIndices === reshapedIndices).toBeTrue();
    expect(result.outputShape === reshapedShape).toBeTrue();
  });

  it('retains pooled values and indexes in kernel order', () => {
    const input = new Tensor<Rank.R4>([1, 2, 2, 1], 'float32', {}, 34);
    const pooled = new Tensor<Rank.R4>([1, 1, 1, 1], 'float32', {}, 35);
    const indexes = new Tensor<Rank.R4>([1, 1, 1, 1], 'int32', {}, 36);
    spyOn(ENGINE, 'startScope');
    spyOn(ENGINE, 'endScope');
    spyOn(ENGINE, 'runKernel').and.returnValue([pooled, indexes]);
    const result = maxPoolWithArgmax(input, 2, 1, 'valid');
    expect(Object.keys(result)).toEqual(['result', 'indexes']);
    expect(result.result === pooled).toBeTrue();
    expect(result.indexes === indexes).toBeTrue();
  });

  it('rejects incomplete or surplus multi-output kernel results', () => {
    const input = new Tensor<Rank.R4>([1, 2, 2, 1], 'float32', {}, 37);
    spyOn(ENGINE, 'startScope');
    const endScope = spyOn(ENGINE, 'endScope');
    const dispatch = spyOn(ENGINE, 'runKernel').and.returnValues(
        [input], [input, input, input]);
    expect(() => maxPoolWithArgmax(input, 2, 1, 'valid'))
        .toThrowError('Expected an array with exactly 2 elements.');
    expect(() => maxPoolWithArgmax(input, 2, 1, 'valid'))
        .toThrowError('Expected an array with exactly 2 elements.');
    expect(dispatch.calls.count()).toBe(2);
    expect(endScope).toHaveBeenCalledWith(null);
  });

  it('requires test fixture entries without changing zero or null values', () => {
    const fixture = [0, null];
    expect(requiredTestElement(fixture, 0)).toBe(0);
    expect(requiredTestElement(fixture, 1)).toBeNull();
    expect(() => requiredTestElement(fixture, 2))
        .toThrowError('Missing required test element at index 2.');
  });
});

describe('checked rejection fixtures', () => {
  it('retains error messages, including cross-realm error-like objects', () => {
    expect(requiredTestErrorMessage(new Error('bad input'))).toBe('bad input');
    expect(requiredTestErrorMessage({message: 'bad input'})).toBe('bad input');
    expect(() => requiredTestErrorMessage('bad input')).toThrowError();
    expect(() => requiredTestErrorMessage(null)).toThrowError();
  });
  it('reports non-Error promise rejections without dereferencing them', () => {
    expect(testFailureDescription({stack: 'stack', message: 'message'})).toBe('stack');
    expect(testFailureDescription({message: 'message'})).toBe('message');
    expect(testFailureDescription('network failure')).toBe('network failure');
    expect(testFailureDescription(null)).toBe('null');
  });
});


describe('checked gradient tape and encoded weights', () => {
  it('keeps ordered paths and prunes an input unrelated to x', () => {
    const x = new Tensor<Rank.R1>([1], 'float32', {}, 71);
    const middle = new Tensor<Rank.R1>([1], 'float32', {}, 72);
    const orphan = new Tensor<Rank.R1>([1], 'float32', {}, 73);
    const y = new Tensor<Rank.R1>([1], 'float32', {}, 74);
    const tape: TapeNode[] = [
      {id: 1, kernelName: 'first', inputs: {x}, outputs: [middle]},
      {id: 2, kernelName: 'second', inputs: {middle, orphan}, outputs: [y]}
    ];
    const filtered = getFilteredNodesXToY(tape, [x], y);
    expect(filtered.map(node => node.id)).toEqual([1, 2]);
    expect(requiredTestElement(filtered, 1).inputs).toEqual({middle});
    expect(requiredTestElement(tape, 1).inputs).toEqual({middle, orphan});
  });
  it('preserves half-float signs, special values and empty buffers', () => {
    const decode = getFloat16Decoder();
    const decoded = decode(new Uint16Array([0, 0x8000, 0x3c00, 0xc000, 0x7c00, 0x7e00]));
    expect(Object.is(requiredTestElement(decoded, 1), -0)).toBeTrue();
    expect(Array.from(decoded)).toEqual([0, -0, 1, -2, Infinity, NaN]);
    expect(decode(new Uint16Array(0)).length).toBe(0);
  });
});


describe('complex component storage contracts', () => {
  it('keeps real and imaginary data identity, order and original shapes', () => {
    const real: TensorInfo = {dataId: {}, dtype: 'float32', shape: [6]};
    const imag: TensorInfo = {dataId: {}, dtype: 'float32', shape: [6]};
    const parts = {real, imag};
    expect(requiredComplexParts({complexTensorInfos: parts})).toBe(parts);
    const shape = [2, 3];
    const [realView, imagView] = complexComponentViews(parts, shape);
    expect(realView.dataId).toBe(real.dataId);
    expect(imagView.dataId).toBe(imag.dataId);
    expect(realView.shape).toBe(shape);
    expect(imagView.shape).toBe(shape);
    expect(realView.dtype).toBe('float32');
    expect(imagView.dtype).toBe('float32');
    expect(real.shape).toEqual([6]);
    expect(imag.shape).toEqual([6]);
    expect(() => requiredComplexParts({})).toThrowError('Missing complex tensor components.');
  });
});

describe('optional backend and I/O extension contracts', () => {
  it('permits partial backends and rejects unsupported operations', () => {
    class PartialBackend extends KernelBackend {
      override refCount(): number {
        return 0;
      }
    }
    const backend: KernelBackend = new PartialBackend();
    expect(backend.refCount({})).toBe(0);
    expect(() => backend.readSync({})).toThrowError(/not yet implemented/);
    expect(() => backend.disposeData({})).toThrowError(/not yet implemented/);
  });

  it('preserves independent handler capabilities and float16 metadata', () => {
    const loadOnly = {
      load: async (): Promise<ModelArtifacts> => ({})
    } satisfies IOHandler;
    const saveOnly = {
      save: async () => ({modelArtifactsInfo: {
        dateSaved: new Date(0), modelTopologyType: 'JSON' as const
      }})
    } satisfies IOHandler;
    expect(Object.keys(loadOnly)).toEqual(['load']);
    expect(Object.keys(saveOnly)).toEqual(['save']);
    const spec: WeightsManifestEntry = {
      name: 'half', shape: [1], dtype: 'float32',
      quantization: {dtype: 'float16'}
    };
    expect(spec).toEqual({
      name: 'half', shape: [1], dtype: 'float32',
      quantization: {dtype: 'float16'}
    });
  });
});


describe('checked engine storage and tape membership', () => {
  it('retains tidy overload defaults and scope cleanup on failure', () => {
    const engine = new Engine(new Environment({}));
    expect(engine.tidy(() => 3)).toBe(3);
    expect(engine.tidy(() => 4, null)).toBe(4);
    expect(engine.tidy('named', () => 5)).toBe(5);
    expect(() => engine.tidy('missing')).toThrowError('Please provide a function to tidy()');
    expect(() => engine.tidy('throwing', () => {
      throw new Error('tidy failure');
    })).toThrowError('tidy failure');
    expect(engine.state.activeScope).toBeNull();
    expect(engine.state.scopeStack).toEqual([]);
  });
  it('restores parent scope identity and clears the final scope', () => {
    const engine = new Engine(new Environment({}));
    engine.startScope('outer');
    const outer = engine.state.activeScope;
    engine.startScope('inner');
    expect(engine.state.activeScope.id).not.toBe(outer.id);
    engine.endScope();
    expect(engine.state.activeScope).toBe(outer);
    expect(engine.state.scopeStack).toEqual([outer]);
    engine.endScope();
    expect(engine.state.activeScope).toBeNull();
    expect(engine.state.scopeStack).toEqual([]);
  });
  it('routes registered reads and rejects missing data without disposal side effects', () => {
    const engine = new Engine(new Environment({}));
    const backend = new KernelBackend();
    const dataId = {};
    const values = new Float32Array([0]);
    spyOn(backend, 'readSync').and.returnValue(values);
    engine.state.tensorInfo.set(dataId, {backend, bytes: 4, dtype: 'float32', shape: [1]});
    engine.state.numDataBuffers = 1;
    expect(engine.readSync(dataId)).toBe(values);
    expect(() => engine.readSync({})).toThrowError(/Tensor data is not registered/);
    expect(() => engine.read({})).toThrowError(/Tensor data is not registered/);
    engine.removeDataId(dataId, new KernelBackend());
    expect(engine.state.numDataBuffers).toBe(1);
    engine.removeDataId(dataId, backend);
    engine.removeDataId(dataId, backend);
    expect(engine.state.numDataBuffers).toBe(0);
  });
  it('retains only connected tape nodes in original order including zero IDs', () => {
    const x = new Tensor<Rank.R1>([1], 'float32', {}, 0);
    const middle = new Tensor<Rank.R1>([1], 'float32', {}, 1);
    const other = new Tensor<Rank.R1>([1], 'float32', {}, 2);
    const y = new Tensor<Rank.R1>([1], 'float32', {}, 3);
    const tape: TapeNode[] = [
      {id: 0, kernelName: 'first', inputs: {x}, outputs: [middle]},
      {id: 1, kernelName: 'irrelevant', inputs: {x}, outputs: [other]},
      {id: 2, kernelName: 'last', inputs: {middle}, outputs: [y]}
    ];
    expect(getFilteredNodesXToY(tape, [x], y).map(node => node.id)).toEqual([0, 2]);
    expect(getFilteredNodesXToY(tape, [], y)).toEqual([]);
  });
});

describe('saved broadcast operands', () => {
  it('preserves operand identity and computes the broadcast output shape', () => {
    const a = new Tensor<Rank.R2>([1, 3], 'float32', {}, 71);
    const b = new Tensor<Rank.R2>([2, 1], 'float32', {}, 72);
    const operands = savedBroadcastOperands([a, b]);
    expect(operands.a).toBe(a);
    expect(operands.b).toBe(b);
    expect(operands.outShape).toEqual([2, 3]);
    expect(() => savedBroadcastOperands([a])).toThrowError();
    expect(() => savedBroadcastOperands([a, b, a])).toThrowError();
  });
});

describe('optimizer gradient lookup', () => {
  it('retains list order and uses the original position rather than the name', () => {
    const a = new Tensor<Rank.R1>([1], 'float32', {}, 81);
    const b = new Tensor<Rank.R1>([1], 'float32', {}, 82);
    const list = [{name: 'b', tensor: b}, {name: 'a', tensor: a}];
    expect(gradientNames(list)).toEqual(['b', 'a']);
    expect(gradientAt(list, 'a', 0)).toBe(b);
    expect(gradientAt(list, 'b', 1)).toBe(a);
    expect(() => gradientAt(list, 'missing', 2)).toThrowError(
        'Missing kernel entry at index 2.');
  });

  it('looks up map values by name and retains missing-gradient skips', () => {
    const a = new Tensor<Rank.R1>([1], 'float32', {}, 83);
    const map: NamedTensorMap = {a, skipped: null};
    expect(gradientNames(map)).toEqual(['a', 'skipped']);
    expect(gradientAt(map, 'a', 99)).toBe(a);
    expect(gradientAt(map, 'skipped', 0)).toBeNull();
    expect(gradientAt(map, 'missing', 0)).toBeNull();
  });
});

describe('CPU-forwarded binary input storage', () => {
  it('validates both operands before decoding and preserves numeric identity', () => {
    const a = new Float32Array([0, 2]);
    const b = new Int32Array([-1, 3]);
    const error = 'Invalid binary pair storage';
    const [first, second] = binaryInputPair([a, b], [false, false], error);
    expect(first).toBe(a);
    expect(second).toBe(b);
    // CG305: The missing-right-input fixture deliberately contains undefined to test validation.
    //@cg-expect-error
    expect(() => binaryInputPair([a, undefined], [true, false], error))
        .toThrowError(error);
    // CG305: The missing-left-input fixture deliberately contains undefined to test validation.
    //@cg-expect-error
    expect(() => binaryInputPair([undefined, b], [false, false], error))
        .toThrowError(error);
    expect(binaryInputPair([[], []], [true, true], error)).toEqual([[], []]);
  });

  it('preserves numeric storage identity and rejects mismatched representations', () => {
    const numbers = new Float32Array([0, -1, 2]);
    const error = 'Invalid binary storage';
    expect(binaryInputValues(numbers, false, error)).toBe(numbers);
    expect(() => binaryInputValues(numbers, true, error)).toThrowError(error);
    expect(() => binaryInputValues([new Uint8Array([65])], false, error))
        .toThrowError(error);
    expect(binaryInputValues([], true, error)).toEqual([]);
  });
});


describe('container traversal with absent and repeated entries', () => {
  it('retains tensor identity and skips absent values and cycles', () => {
    const value = new Tensor<Rank.R1>([1], 'float32', {}, 84);
    const container: TensorContainerObject = {value, empty: null};
    container['nested'] = [value, null, container];
    expect(getTensorsInContainer(container)).toEqual([value]);
  });
});

describe('padding slice gradient contract', () => {
  it('retains the registered gradient identity, lazy slicing and exact coordinates', () => {
    const x = new Tensor<Rank.R2>([2, 3], 'float32', {}, 91);
    const dy = new Tensor<Rank.R2>([5, 7], 'float32', {}, 92);
    spyOn(ENGINE, 'startScope');
    spyOn(ENGINE, 'endScope');
    const dispatch = spyOn(ENGINE, 'runKernel').and.returnValue(x);
    expect(padV2GradConfig.gradFunc).toBe(paddingSliceGradient);
    expect(mirrorPadGradConfig.gradFunc).toBe(paddingSliceGradient);
    const paddings: Array<[number, number]> = [[1, 2], [3, 1]];
    const result = paddingSliceGradient(dy, [x], {paddings});
    expect(dispatch).not.toHaveBeenCalled();
    expect(result.x()).toBe(x);
    expect(dispatch).toHaveBeenCalledWith(Slice, {x: dy}, {begin: [1, 3], size: [2, 3]});
    expect(() => paddingSliceGradient(dy, [], {paddings})).toThrowError();
  });
});

describe('GPU tensor reference retention', () => {
  it('retains only the selected data ID and preserves its metadata', () => {
    const real: TensorInfo = {dataId: {}, shape: [2], dtype: 'float32'};
    const imag: TensorInfo = {dataId: {}, shape: [2], dtype: 'float32'};
    const retain = jasmine.createSpy('retain');
    const data = {complexTensorInfos: {real, imag}};
    const result = retainComplexComponent(data, 'imag', retain);
    expect(result).not.toBe(imag);
    expect(result.dataId).toBe(imag.dataId);
    expect(result.shape).toBe(imag.shape);
    expect(result.dtype).toBe(imag.dtype);
    expect(retain.calls.count()).toBe(1);
    expect(retain).toHaveBeenCalledWith(imag.dataId);
    retain.calls.reset();
    const realView = retainTensorInfo(real, retain);
    expect(realView).not.toBe(real);
    expect(realView.dataId).toBe(real.dataId);
    expect(realView.shape).toBe(real.shape);
    expect(retain.calls.count()).toBe(1);
    expect(retain).toHaveBeenCalledWith(real.dataId);
    retain.calls.reset();
    expect(() => retainComplexComponent({}, 'real', retain)).toThrowError(
        'Missing complex tensor components.');
    expect(retain).not.toHaveBeenCalled();
  });
});


describe('environment query capture contract', () => {
  it('decodes names and values and preserves empty or omitted values', () => {
    expect(getQueryParams('?a%20b=x%3Dy&empty=&missing&repeat=1&repeat=2'))
        .toEqual({'a b': 'x=y', empty: '', missing: '', repeat: '2'});
  });
});


describe('shared stack and GPU concat dispatch contracts', () => {
  const first: TensorInfo = {dataId: {}, shape: [2], dtype: 'float32'};
  const second: TensorInfo = {dataId: {}, shape: [2], dtype: 'float32'};
  const empty: TensorInfo = {dataId: {}, shape: [0], dtype: 'float32'};
  it('preserves stack single-input ownership and ordered intermediate disposal', () => {
    const expandedFirst: TensorInfo = {dataId: {}, shape: [1, 2], dtype: 'float32'};
    const expandedSecond: TensorInfo = {dataId: {}, shape: [1, 2], dtype: 'float32'};
    const output: TensorInfo = {dataId: {}, shape: [2, 2], dtype: 'float32'};
    const expand = jasmine.createSpy<(x: TensorInfo, axis: number) => TensorInfo>('expand')
        .and.callFake(x => x === first ? expandedFirst : expandedSecond);
    const concatenate = jasmine.createSpy('concatenate').and.returnValue(output);
    const dispose = jasmine.createSpy<(x: TensorInfo) => void>('dispose');
    expect(packTensorInfos([first], 0, expand, concatenate, dispose)).toBe(expandedFirst);
    expect(concatenate).not.toHaveBeenCalled();
    expect(dispose).not.toHaveBeenCalled();
    expand.calls.reset();
    expect(packTensorInfos([first, second], 0, expand, concatenate, dispose)).toBe(output);
    expect(expand.calls.allArgs()).toEqual([[first, 0], [second, 0]]);
    expect(concatenate).toHaveBeenCalledWith([expandedFirst, expandedSecond], 0);
    expect(dispose.calls.allArgs()).toEqual([[expandedFirst], [expandedSecond]]);
    expand.calls.reset();
    expect(() => packTensorInfos([first, empty], 0, expand, concatenate, dispose)).toThrowError(/matching shapes/);
    expect(expand).not.toHaveBeenCalled();
  });
  it('validates GPU concat, keeps empty allocation and retains only surviving input', () => {
    const output: TensorInfo = {dataId: {}, shape: [4], dtype: 'float32'};
    const makeEmpty = jasmine.createSpy('makeEmpty').and.returnValue(empty);
    const retain = jasmine.createSpy('retain').and.returnValue(first);
    const concatenate = jasmine.createSpy('concatenate').and.returnValue(output);
    expect(concatGpuTensorInfos([empty, empty], 0, makeEmpty, retain, concatenate)).toBe(empty);
    expect(makeEmpty).toHaveBeenCalledWith([0], 'float32');
    expect(concatGpuTensorInfos([empty, first], -1, makeEmpty, retain, concatenate)).toBe(first);
    expect(retain).toHaveBeenCalledWith(first);
    expect(concatenate).not.toHaveBeenCalled();
    expect(concatGpuTensorInfos([first, second], -1, makeEmpty, retain, concatenate)).toBe(output);
    expect(concatenate).toHaveBeenCalledWith([first, second], 0);
  });
});

describe('typed gradient dispatch without input erasure', () => {
  it('preserves named operands, attribute identity and kernel selection', () => {
    const dy = new Tensor<Rank.R4>([1, 2, 2, 1], 'float32', {}, 31);
    const x = new Tensor<Rank.R4>([1, 2, 2, 1], 'float32', {}, 32);
    const filter = new Tensor<Rank.R3>([1, 1, 1], 'float32', {}, 33);
    const attrs = {alignCorners: true, halfPixelCenters: false};
    const dispatch = spyOn(ENGINE, 'runKernel').and.returnValue(dy);
    for (const gradients of [
      eluGradConfig.gradFunc(dy, [x], {}),
      resizeBilinearGradConfig.gradFunc(dy, [x], attrs),
      resizeNearestNeighborGradConfig.gradFunc(dy, [x], attrs),
      dilation2dGradConfig.gradFunc(dy, [x, filter], attrs)
    ]) {
      Object.values(gradients).forEach(gradient => expect(gradient()).toBe(dy));
    }
    // CG305: The dispatch spy records arbitrary arguments and the assertion compares them exactly.
    //@cg-expect-error
    expect(dispatch.calls.allArgs()).toEqual([
      [EluGrad, {dy, y: x}],
      [ResizeBilinearGrad, {dy, images: x}, attrs],
      [ResizeNearestNeighborGrad, {dy, images: x}, attrs],
      [Dilation2DBackpropInput, {x, filter, dy}, attrs],
      [Dilation2DBackpropFilter, {x, filter, dy}, attrs]
    ]);
  });
});

describe('typed engine and split dispatch', () => {
  it('keeps add operands, split attributes and ordered output identity', () => {
    const a = new Tensor<Rank.R1>([3], 'float32', {}, 101);
    const b = new Tensor<Rank.R1>([3], 'float32', {}, 102);
    const sum = new Tensor<Rank.R1>([3], 'float32', {}, 103);
    const first = new Tensor<Rank.R1>([1], 'float32', {}, 104);
    const second = new Tensor<Rank.R1>([2], 'float32', {}, 105);
    const outputs = [first, second];
    spyOn(ENGINE, 'startScope');
    spyOn(ENGINE, 'endScope');
    const dispatch = spyOn(ENGINE, 'runKernel').and.returnValues(sum, outputs);
    expect(add(a, b)).toBe(sum);
    const sizes = [1, 2];
    expect(split(a, sizes, -1)).toBe(outputs);
    // CG305: The dispatch spy records arbitrary arguments and the assertion compares them exactly.
    //@cg-expect-error
    expect(dispatch.calls.allArgs()).toEqual([
      [Add, {a, b}],
      [SplitV, {x: a}, {numOrSizeSplits: sizes, axis: -1}]
    ]);
  });
});


describe('shared backend string storage and synchronous buffers', () => {
  it('encodes only nonempty string storage and keeps encoded and numeric inputs distinct', () => {
    const strings = ['é', ''];
    const encoded = fromStringArrayToUint8(strings);
    expect(isUnencodedStringStorage('string', strings)).toBeTrue();
    expect(isUnencodedStringStorage('string', encoded)).toBeFalse();
    expect(isUnencodedStringStorage('string', [])).toBeFalse();
    // CG305: Undefined storage is deliberately tested as a negative string-storage case.
    //@cg-expect-error
    expect(isUnencodedStringStorage('string', undefined)).toBeFalse();
    expect(isUnencodedStringStorage('float32', new Float32Array([0]))).toBeFalse();
    const info: TensorInfo = {dataId: {}, shape: [2], dtype: 'string'};
    expect(bufferFromBackendValues<Rank.R1, 'string'>(info, encoded).values)
        .toEqual(strings);
    expect(bufferFromBackendValues<Rank.R1, 'string'>({...info, shape: [0]}, []).values)
        .toEqual([]);
    expect(() => bufferFromBackendValues<Rank.R1, 'string'>(info, [requiredTestElement(encoded, 0)]))
        .toThrowError('Failed to decode encoded string bytes into utf-8');
  });
  it('preserves numeric storage identity and shape', () => {
    const values = new Float32Array([0, -2]);
    const info: TensorInfo = {dataId: {}, shape: [2], dtype: 'float32'};
    const result = bufferFromBackendValues<Rank.R1, 'float32'>(info, values);
    expect(result.values).toBe(values);
    expect(result.shape).toEqual([2]);
  });
});

describe('shared concat matrix and complex dispatch', () => {
  it('preserves both backend reshape conventions and final shape', () => {
    const a: TensorInfo = {dataId: {}, shape: [2, 3, 4], dtype: 'float32'};
    const b: TensorInfo = {dataId: {}, shape: [2, 1, 4], dtype: 'float32'};
    const calls: number[][] = [];
    const reshape = (input: TensorInfo, shape: number[]): TensorInfo => {
      calls.push(shape);
      return {...input, shape};
    };
    const inferred = computeConcatMatrices([a, b], 1, reshape, 'infer');
    expect(inferred.outShape).toEqual([2, 4, 4]);
    expect(calls).toEqual([[-1, 12], [-1, 4]]);
    expect(inferred.tensors2D.map(t => t.dataId)).toEqual([a.dataId, b.dataId]);
    calls.length = 0;
    const explicit = computeConcatMatrices([a, b], 1, reshape, 'explicit');
    expect(explicit.outShape).toEqual(inferred.outShape);
    expect(calls).toEqual([[2, 12], [2, 4]]);
    calls.length = 0;
    reshapeConcatInputs2D([{...a, shape: [0, 3]}], 1, reshape, 'explicit');
    expect(calls).toEqual([[0, 3]]);
  });

  it('extracts, concatenates, combines and releases components in order', () => {
    const a: TensorInfo = {dataId: {}, shape: [1], dtype: 'complex64'};
    const b: TensorInfo = {dataId: {}, shape: [1], dtype: 'complex64'};
    const events: string[] = [];
    const component = (name: string, input: TensorInfo): TensorInfo => {
      events.push(name + (input === a ? 'a' : 'b'));
      return {dataId: {}, shape: [1], dtype: 'float32'};
    };
    const parts: TensorInfo[] = [];
    const concatenated: TensorInfo[] = [];
    const output: TensorInfo = {dataId: {}, shape: [2], dtype: 'complex64'};
    const result = concatComplexTensorInfos(
        [a, b], 0, {
          real: input => {const t = component('real', input); parts.push(t); return t;},
          imag: input => {const t = component('imag', input); parts.push(t); return t;},
          concatenate: (inputs, axis) => {
          expect(axis).toBe(0);
          expect(inputs.length).toBe(2);
          events.push('concat');
          const t: TensorInfo = {dataId: {}, shape: [2], dtype: 'float32'};
          concatenated.push(t);
          return t;
        },
          combine: (real, imag) => {
          expect([real, imag]).toEqual(concatenated);
          events.push('combine');
          return output;
        },
          dispose: input => {
          events.push('dispose');
          expect(input).toBe(requiredTestElement(parts.concat(concatenated),
              events.filter(e => e === 'dispose').length - 1));
          }
        });
    expect(result).toBe(output);
    expect(events).toEqual(['reala', 'realb', 'imaga', 'imagb',
      'concat', 'concat', 'combine', 'dispose', 'dispose', 'dispose',
      'dispose', 'dispose', 'dispose']);
  });
});

describe('shared NMS tensor allocation contracts', () => {
  it('keeps V3 indices, V4 padding/count and V5 scores distinct', () => {
    const values: [Float32Array, Float32Array] = [
      new Float32Array([0, 0, 1, 1, 0, 0, 1, 1, 2, 2, 3, 3]),
      new Float32Array([0.9, 0.8, 0.7])
    ];
    const allocations: Array<{shape: number[], dtype: 'int32'|'float32',
      values: Int32Array|Float32Array}> = [];
    const backend = {
      makeTensorInfo(shape: number[], dtype: 'int32'|'float32',
          values: Int32Array|Float32Array): TensorInfo {
        allocations.push({shape, dtype, values});
        return {dataId: {}, shape, dtype};
      }
    };
    const attrs = {maxOutputSize: 3, iouThreshold: 0.5, scoreThreshold: 0};
    expect(runNmsV3Kernel(values, attrs, backend).shape).toEqual([2]);
    expect(runNmsV4Kernel(values, {...attrs, padToMaxOutputSize: true}, backend)
        .map(t => t.shape)).toEqual([[3], []]);
    expect(runNmsV5Kernel(values, {...attrs, softNmsSigma: 0}, backend)
        .map(t => t.shape)).toEqual([[2], [2]]);
    expect(allocations).toEqual([
      {shape: [2], dtype: 'int32', values: new Int32Array([0, 2])},
      {shape: [3], dtype: 'int32', values: new Int32Array([0, 2, 0])},
      {shape: [], dtype: 'int32', values: new Int32Array([2])},
      {shape: [2], dtype: 'int32', values: new Int32Array([0, 2])},
      {shape: [2], dtype: 'float32', values: new Float32Array([0.9, 0.7])}
    ]);
  });
});

describe('required tensor list and ragged output contracts', () => {
  it('rejects a missing first operand before dispatch', () => {
    spyOn(ENGINE, 'startScope');
    spyOn(ENGINE, 'endScope');
    const dispatch = spyOn(ENGINE, 'runKernel');
    const missing = new Array<Tensor>(1);
    expect(() => addN(missing)).toThrowError(/Missing kernel entry/);
    expect(() => concat(missing)).toThrowError(/Missing kernel entry/);
    expect(() => stack(missing)).toThrowError(/Missing kernel entry/);
    expect(dispatch).not.toHaveBeenCalled();
  });

  it('preserves ragged split order and requires a dense output', () => {
    const splits = new Tensor<Rank.R1>([2], 'int32', {}, 101);
    const values = new Tensor<Rank.R1>([1], 'float32', {}, 102);
    const indices = new Tensor<Rank.R1>([1], 'int32', {}, 103);
    spyOn(ENGINE, 'startScope');
    spyOn(ENGINE, 'endScope');
    const dispatch = spyOn(ENGINE, 'runKernel')
        .and.returnValues([splits, values], [values], []);
    const ragged = raggedGather([splits], values, indices, 1);
    expect(ragged.outputNestedSplits.length).toBe(1);
    expect(ragged.outputNestedSplits.includes(splits)).toBeTrue();
    expect(ragged.outputDenseValues === values).toBeTrue();
    const dense = raggedGather([splits], values, indices, 0);
    expect(dense.outputNestedSplits.length).toBe(0);
    expect(dense.outputDenseValues === values).toBeTrue();
    expect(() => raggedGather([splits], values, indices, 0))
        .toThrowError(/Missing kernel entry/);
    expect(dispatch).toHaveBeenCalledTimes(3);
  });
});

describe('shared pooling dispatch', () => {
  it('keeps two-dimensional average cast, maximum identity and attributes', () => {
    const input = new Tensor<Rank.R4>([1, 2, 2, 1], 'float32', {}, 81);
    const pooled = new Tensor<Rank.R4>([1, 1, 1, 1], 'float32', {}, 82);
    const casted = new Tensor<Rank.R4>([1, 1, 1, 1], 'float32', {}, 83);
    spyOn(ENGINE, 'startScope');
    spyOn(ENGINE, 'endScope');
    const dispatch = spyOn(ENGINE, 'runKernel').and.returnValues(pooled, casted, pooled);
    expect(avgPool(input, 2, 1, 'valid')).toBe(casted);
    expect(maxPool(input, 2, 1, 'valid')).toBe(pooled);
    // CG305: The dispatch spy captures the exact pooling invocation arguments.
    //@cg-expect-error
    expect(dispatch.calls.allArgs()).toEqual([
      // CG305: The expected average-pool attributes explicitly retain an omitted rounding mode.
      //@cg-expect-error
      [AvgPool, {x: input}, {filterSize: 2, strides: 1, pad: 'valid', dimRoundingMode: undefined}],
      [Cast, {x: pooled}, {dtype: 'float32'}],
      // CG305: The expected max-pool attributes explicitly retain an omitted rounding mode.
      //@cg-expect-error
      [MaxPool, {x: input}, {filterSize: 2, strides: 1, pad: 'valid', dimRoundingMode: undefined}]
    ]);
  });

  it('restores unbatched 3D output after the average-only cast', () => {
    const input = new Tensor<Rank.R4>([2, 2, 2, 1], 'float32', {}, 84);
    const batched = new Tensor<Rank.R5>([1, 2, 2, 2, 1], 'float32', {}, 85);
    const pooled = new Tensor<Rank.R5>([1, 1, 1, 1, 1], 'float32', {}, 86);
    const casted = new Tensor<Rank.R5>([1, 1, 1, 1, 1], 'float32', {}, 87);
    const restored = new Tensor<Rank.R4>([1, 1, 1, 1], 'float32', {}, 88);
    spyOn(ENGINE, 'startScope');
    spyOn(ENGINE, 'endScope');
    const dispatch = spyOn(ENGINE, 'runKernel').and.returnValues(
        batched, pooled, casted, restored, batched, pooled, restored);
    expect(avgPool3d(input, 2, 1, 'valid')).toBe(restored);
    expect(maxPool3d(input, 2, 1, 'valid')).toBe(restored);
    // CG305: The dispatch spy returns arbitrary argument arrays; this assertion selects the kernel names.
    //@cg-expect-error
    expect(dispatch.calls.allArgs().map(args => args[0])).toEqual(
        [Reshape, AvgPool3D, Cast, Reshape, Reshape, MaxPool3D, Reshape]);
    // CG305: The dispatch spy captures arbitrary argument tuples for exact comparison.
    //@cg-expect-error
    expect(dispatch.calls.argsFor(3)).toEqual(
        [Reshape, {x: casted}, {shape: [1, 1, 1, 1]}]);
    // CG305: The dispatch spy captures arbitrary argument tuples for exact comparison.
    //@cg-expect-error
    expect(dispatch.calls.argsFor(6)).toEqual(
        [Reshape, {x: pooled}, {shape: [1, 1, 1, 1]}]);
  });

  it('rejects invalid average strides before dispatch and preserves layout errors', () => {
    const input = new Tensor<Rank.R5>([1, 2, 2, 2, 1], 'float32', {}, 89);
    spyOn(ENGINE, 'startScope');
    spyOn(ENGINE, 'endScope');
    const dispatch = spyOn(ENGINE, 'runKernel');
    expect(() => avgPool3d(input, 2, 0, 'valid')).toThrowError(/Stride must be > 0/);
    expect(() => maxPool3d(input, 2, 1, 'valid', 'floor', 'NCDHW'))
        .toThrowError(/Only NDHWC/);
    expect(dispatch).not.toHaveBeenCalled();
  });
});


describe('matched division and remainder dispatch', () => {
  it('preserves kernel names, operand identity and integer division selection', () => {
    const a = new Tensor<Rank.R1>([2], 'int32', {}, 91);
    const b = new Tensor<Rank.R1>([1], 'int32', {}, 92);
    const x = new Tensor<Rank.R1>([2], 'float32', {}, 93);
    const y = new Tensor<Rank.R1>([1], 'float32', {}, 94);
    spyOn(ENGINE, 'startScope');
    spyOn(ENGINE, 'endScope');
    const dispatch = spyOn(ENGINE, 'runKernel').and.returnValues(a, a, a, x);
    expect(floorDiv(a, b)).toBe(a);
    expect(mod(a, b)).toBe(a);
    expect(div(a, b)).toBe(a);
    expect(div(x, y)).toBe(x);
    // CG305: The dispatch spy captures arbitrary argument tuples for exact comparison.
    //@cg-expect-error
    expect(dispatch.calls.allArgs()).toEqual([
      [FloorDiv, {a, b}], [Mod, {a, b}], [FloorDiv, {a, b}],
      [RealDiv, {a: x, b: y}, {}]
    ]);
  });
});

describe('scatter update shape diagnostics', () => {
  it('reports the compared output axis when slice and batch ranks differ', () => {
    const indices = new Tensor<Rank.R2>([2, 2], 'int32', {}, 210);
    const updates = new Tensor<Rank.R2>([2, 4], 'float32', {}, 211);
    expect(() => validateUpdateShape([3, 5, 4], indices, updates)).not.toThrow();
    expect(() => validateUpdateShape([3, 5, 6], indices, updates))
        .toThrowError(/updates.shape\[1\] \(4\) != shape\[2\] \(6\)/);
  });
});

describe('saved operand validation', () => {
  it('rejects truncated and sparse saved operands before gradient dispatch', () => {
    const dy = new Tensor<Rank.R1>([1], 'float32', {}, 220);
    expect(() => greaterEqualGradConfig.gradFunc(dy, [], {}))
        .toThrowError(/exactly 2 elements/);
    expect(() => greaterEqualGradConfig.gradFunc(dy, new Array<Tensor>(2), {}))
        .toThrowError(/missing element/);
    expect(() => tileGradConfig.gradFunc(dy, [], {reps: [1]}))
        .toThrowError(/exactly 1 elements/);
  });
});


describe('backend initialisation failure recovery', () => {
  it('returns false for synchronous and asynchronous non-Error failures', async () => {
    const engine = new Engine(new Environment({}));
    engine.registerBackend('sync-failure', () => {throw null;});
    engine.registerBackend('async-failure', async () => {throw null;});
    expect(await engine.setBackend('sync-failure')).toBeFalse();
    expect(await engine.setBackend('async-failure')).toBeFalse();
    const backend = new KernelBackend();
    engine.registerBackend('replacement', () => backend);
    expect(await engine.setBackend('replacement')).toBeTrue();
    expect(engine.backend).toBe(backend);
  });
});


describe('backend selection and registry contracts', () => {
  it('keeps synchronous and cached selections when an earlier factory completes', async () => {
    for (const cached of [false, true]) {
      const engine = new Engine(new Environment({}));
      const previous = new KernelBackend();
      const selected = new KernelBackend();
      let finish: (backend: KernelBackend) => void;
      const pending = new Promise<KernelBackend>(resolve => {finish = resolve;});
      engine.registerBackend('pending', () => pending);
      engine.registerBackend('selected', () => selected);
      if (cached) {
        expect(engine.findBackend('selected')).toBe(selected);
      }
      const switching = engine.setBackend('pending');
      expect(await engine.setBackend('selected')).toBeTrue();
      expect(engine.backend).toBe(selected);
      finish(previous);
      expect(await switching).toBeFalse();
      expect(engine.backendName).toBe('selected');
      expect(engine.backend).toBe(selected);
    }
  });

  it('does not resurrect a removed lazy backend', async () => {
    const engine = new Engine(new Environment({}));
    let finish: (backend: KernelBackend) => void;
    const pending = new Promise<KernelBackend>(resolve => {finish = resolve;});
    engine.registerBackend('lazy', () => pending);
    expect(engine.findBackend('lazy')).toBeNull();
    const ready = engine.ready();
    engine.removeBackend('lazy');
    finish(new KernelBackend());
    await ready;
    expect(engine.findBackend('lazy')).toBeNull();
    expect(engine.backendNames()).toEqual([]);
    expect(Object.keys(engine.registry)).toEqual([]);
  });

  it('reuses a completed lazy factory after ready and treats only own names as registered', async () => {
    const engine = new Engine(new Environment({}));
    const backend = new KernelBackend();
    let calls = 0;
    expect(engine.findBackend('toString')).toBeNull();
    expect(engine.findBackendFactory('constructor')).toBeNull();
    engine.registerBackend('failed', () => {throw new Error('failed');}, 0);
    expect(engine.findBackend('failed')).toBeNull();
    expect(engine.registerBackend('__proto__', async () => {
      calls++;
      return backend;
    }, 2)).toBeTrue();
    expect(() => engine.backend).toThrowError(/highest priority backend/);
    await engine.ready();
    expect(engine.backend).toBe(backend);
    expect(engine.backendName).toBe('__proto__');
    expect(calls).toBe(1);
    expect(Object.keys(engine.registry)).toEqual(['__proto__']);
  });
});


describe('GPU TopK output ownership', () => {
  it('trims padded indices and releases inputs only after replacement', () => {
    const source: TensorInfo = {dataId: {}, dtype: 'float32', shape: [2, 8]};
    const padded: TensorInfo = {dataId: {}, dtype: 'int32', shape: [2, 4]};
    const trimmed: TensorInfo = {dataId: {}, dtype: 'int32', shape: [2, 3]};
    const gathered: TensorInfo = {dataId: {}, dtype: 'float32', shape: [2, 3]};
    const finalIndices: TensorInfo = {...trimmed, shape: [1, 2, 3]};
    const finalValues: TensorInfo = {...gathered, shape: [1, 2, 3]};
    const originalShape = [1, 2, 8];
    const events: Array<string|TensorInfo> = [];
    const result = finishTopK(source, padded, {batch: 2, k: 3, xShape: originalShape}, {
      sliceIndices: (indices, size) => {
        events.push('slice');
        expect(indices).toBe(padded);
        expect(size).toEqual([2, 3]);
        return trimmed;
      },
      gatherValues: (x, indices) => {
        events.push('gather');
        expect(x).toBe(source);
        expect(indices).toBe(trimmed);
        return gathered;
      },
      reshape: (tensor, shape) => {
        events.push('reshape');
        expect(shape).toEqual([1, 2, 3]);
        return tensor === trimmed ? finalIndices : finalValues;
      },
      dispose: tensor => { events.push(tensor); }
    });
    expect(result).toEqual([finalValues, finalIndices]);
    expect(events).toEqual(['slice', padded, 'gather', source,
      'reshape', trimmed, 'reshape', gathered]);
    expect(originalShape).toEqual([1, 2, 8]);
  });
});

describe('shared GPU bitonic pass ownership', () => {
  it('binds the source on the first merge for k=1 and releases only replaced indices', () => {
    const source: TensorInfo = {dataId: {}, shape: [1, 4], dtype: 'float32'};
    const created: TensorInfo[] = [];
    const disposed: TensorInfo[] = [];
    const uniforms: number[][][] = [];
    const result = runBitonicTopKIndices(
        source, {batch: 1, lastDim: 4, lastDimPow2: 4, kPow2: 1},
        (pass, inputs) => {
          expect(pass.kind).toBe('merge');
          expect(requiredTestElement(inputs, 0)).toBe(source);
          const previous = created.length === 0 ? source :
              requiredTestElement(created, created.length - 1);
          expect(requiredTestElement(inputs, 1)).toBe(previous);
          uniforms.push(pass.uniforms);
          const output: TensorInfo = {dataId: {}, shape: pass.shape, dtype: 'int32'};
          created.push(output);
          return output;
        }, previous => { if (previous !== null) disposed.push(previous); });
    expect(uniforms).toEqual([[[4], [1], [1]], [[4], [0], [1]]]);
    expect(result).toBe(requiredTestElement(created, 1));
    expect(disposed).toEqual([requiredTestElement(created, 0)]);
  });
});

describe('kernel profile formatting', () => {
  it('retains optional timing information and the callback receiver', async () => {
    const noDetail: BackendTimer = {
      timerAvailable: () => true,
      time: async f => { f(); return {kernelMs: 3}; }
    };
    const detail: BackendTimer = {
      timerAvailable: () => true,
      time: async f => {
        f();
        const timing: BackendTimingInfo = {
          kernelMs: 7,
          getExtraProfileInfo(this: BackendTimingInfo): string {
            return String(this.kernelMs);
          }
        };
        return timing;
      }
    };
    const defaultProfile = new Profiler(noDetail).profileKernel('Empty', {}, () => []);
    expect(await defaultProfile.timeMs).toBe(3);
    expect(await defaultProfile.extraInfo).toBe('');
    const customProfile = new Profiler(detail, new Logger()).profileKernel('Empty', {}, () => []);
    expect(await customProfile.timeMs).toBe(7);
    expect(await customProfile.extraInfo).toBe('7');
    const result = new Tensor([1], 'float32', {}, 12);
    const log = spyOn(console, 'log');
    new Logger().logKernelProfile('Profile', result, new Float32Array(1), 1, {});
    expect(log).toHaveBeenCalledTimes(1);
  });
  it('reads the optional timing callback once and retains its receiver', async () => {
    let reads = 0;
    const timer: BackendTimer = {
      timerAvailable: () => true,
      time: async f => {
        f();
        const timing: BackendTimingInfo = {
          kernelMs: 13,
          get getExtraProfileInfo(): () => string {
            reads++;
            const read = reads;
            return function(this: BackendTimingInfo): string {
              return `${this.kernelMs}:${read}`;
            };
          }
        };
        return timing;
      }
    };
    const profile = new Profiler(timer).profileKernel('Empty', {}, () => []);
    expect(await profile.timeMs).toBe(13);
    expect(await profile.extraInfo).toBe('13:1');
    expect(reads).toBe(1);
  });
  it('keeps ordered input descriptions and timing errors', () => {
    const result = new Tensor([2, 3], 'float32', {}, 10);
    const input = new Tensor([], 'float32', {}, 11);
    const log = spyOn(console, 'log');
    new Logger().logKernelProfile('Profile', result, new Float32Array(6),
        {error: 'no timer'}, {scalar: input, matrix: result, absent: null}, 'detail');
    expect(log).toHaveBeenCalledTimes(1);
    // CG305: The logging spy captures arbitrary arguments; the fixture checks its actual message.
    //@cg-expect-error
    const message = log.calls.mostRecent().args[0];
    if (typeof message !== 'string') {
      throw new Error('Expected a formatted kernel profile message.');
    }
    expect(message).toContain('%cno timer');
    expect(message).toContain('scalar: 0D  matrix: 2D 2,3 ');
    expect(message).not.toContain('absent:');
    expect(message).toContain('%cdetail');
  });
});

describe('registry and gradient callback boundaries', () => {
  it('retains the first underscore-delimited registry key component', () => {
    const kernelFunc: KernelFunc = () => ({dataId: {}, shape: [], dtype: 'float32'});
    const a: KernelConfig = {kernelName: 'CheckedA', backendName: 'cg305fixture', kernelFunc};
    const b: KernelConfig = {kernelName: 'CheckedB', backendName: 'cg305fixture_suffix', kernelFunc};
    registerKernel(a);
    registerKernel(b);
    try {
      expect(getKernelsForBackend('cg305fixture')).toEqual([a, b]);
      expect(getKernelsForBackend('cg305fixture_suffix')).toEqual([]);
    } finally {
      unregisterKernel(a.kernelName, a.backendName);
      unregisterKernel(b.kernelName, b.backendName);
    }
  });

  it('reads a gradient callback once and invokes it with the original map receiver', () => {
    const x = new Tensor<Rank.R1>([1], 'float32', {}, 401);
    const y = new Tensor<Rank.R1>([1], 'float32', {}, 402);
    const dy = new Tensor<Rank.R1>([1], 'float32', {}, 403);
    const gradients: {[id: number]: Tensor} = {[y.id]: dy};
    let reads = 0;
    let correctReceiver = false;
    const callbacks: NamedGradientMap = {
      get x() {
        reads++;
        return function(this: NamedGradientMap) {
          correctReceiver = this === callbacks;
          return dy;
        };
      }
    };
    const node: TapeNode = {id: 1, kernelName: 'Receiver', inputs: {x}, outputs: [y],
      gradient: () => callbacks};
    backpropagateGradients(gradients, [node], (fn: () => Tensor) => fn(), add);
    expect(correctReceiver).toBeTrue();
    expect(reads).toBe(1);
    expect(gradients).toEqual({[y.id]: dy, [x.id]: dy});
    const absent: TapeNode = {id: 2, kernelName: 'Absent', inputs: {x}, outputs: [y]};
    expect(() => backpropagateGradients(gradients, [absent], (fn: () => Tensor) => fn(), add))
        .toThrowError('Cannot compute gradient: gradient function not found for Absent.');
  });
});

describe('gradient accumulation validation', () => {
  it('rejects incompatible dtype and shape before changing the accumulated map', () => {
    const x = new Tensor<Rank.R1>([2], 'float32', {}, 301);
    const y = new Tensor<Rank.R1>([2], 'float32', {}, 302);
    const dy = new Tensor<Rank.R1>([2], 'float32', {}, 303);
    const wrongDtype = new Tensor<Rank.R1>([2], 'int32', {}, 304);
    const wrongShape = new Tensor<Rank.R1>([1], 'float32', {}, 305);
    const gradients: {[id: number]: Tensor} = {[y.id]: dy};
    const node: TapeNode = {
      id: 1, kernelName: 'CheckedGradient', inputs: {x}, outputs: [y],
      gradient: () => ({x: () => dy})
    };
    expect(() => backpropagateGradients(gradients, [node], () => wrongDtype, add))
        .toThrowError(/must have 'float32' dtype/);
    expect(gradients).toEqual({[y.id]: dy});
    expect(() => backpropagateGradients(gradients, [node], () => wrongShape, add))
        .toThrowError(/does not match the shape of the input/);
    expect(gradients).toEqual({[y.id]: dy});
    backpropagateGradients(gradients, [node], () => dy, add);
    expect(gradients).toEqual({[y.id]: dy, [x.id]: dy});
  });
});


describe('operation wrapper lifecycle contracts', () => {
  it('preserves the wrapper name and result without reading or copying function metadata', () => {
    const source = (value: number) => value + 1;
    Object.defineProperty(source, 'metadata', {enumerable: true,
      get: (): never => { throw new Error('Unexpected metadata read'); }});
    const wrapped = op({contract_: source});
    expect(wrapped.name).toBe('contract__op');
    expect(Object.keys(wrapped)).toEqual([]);
    expect(wrapped(4)).toBe(5);
    const originalScope = ENGINE.state.activeScope;
    const failed = op({throwing_: (): never => { throw new Error('Original failure'); }});
    expect(() => failed()).toThrowError('Original failure');
    expect(ENGINE.state.activeScope).toBe(originalScope);
  });
});


describe('ordered dispatch and optional kernel attribute contracts', () => {
  it('retains ordered sparse operands and tensor identity at dispatch', () => {
    const a = new Tensor<Rank.R1>([2], 'float32', {}, 701);
    const b = new Tensor<Rank.R1>([2], 'float32', {}, 702);
    const ordered = new Array<Tensor>(4);
    ordered[0] = b;
    ordered[2] = a;
    ordered[3] = b;
    Object.defineProperty(ordered, Symbol.iterator, {
      value: () => { throw new Error('Unexpected ordered iteration'); }
    });
    spyOn(ENGINE, 'startScope');
    spyOn(ENGINE, 'endScope');
    const received: Array<NamedTensorMap|Tensor[]> = [];
    spyOn(ENGINE, 'runKernel').and.callFake(<T extends Tensor|Tensor[]>(
        _name: string, inputs: NamedTensorMap|Tensor[]): T => {
      received.push(inputs);
      return a as T;
    });
    expect(addN(ordered)).toBe(a);
    expect(concat(ordered)).toBe(a);
    expect(stack(ordered)).toBe(a);
    expect(einsum('i,i->i', b, a)).toBe(a);
    expect(received.slice(0, 3).every(inputs => Array.isArray(inputs) &&
        inputs.length === 4 && !(1 in inputs) &&
        Object.is(requiredTestElement(inputs, 0), b) &&
        Object.is(requiredTestElement(inputs, 2), a) &&
        Object.is(requiredTestElement(inputs, 3), b))).toBeTrue();
    expect(requiredTestElement(received, 3)).toEqual([b, a]);
  });

  it('retains own absent, null and explicit attributes at the kernel boundary', () => {
    const x = new Tensor<Rank.R4>([1, 2, 2, 1], 'float32', {}, 703);
    spyOn(ENGINE, 'startScope');
    spyOn(ENGINE, 'endScope');
    const received: Array<{name: string, inputs: NamedTensorMap|Tensor[], attrs: object}> = [];
    const dispatch = spyOn(ENGINE, 'runKernel').and.callFake(
        <T extends Tensor|Tensor[]>(name: string, inputs: NamedTensorMap|Tensor[],
            attrs: NamedAttrMap = null): T => {
          received.push({name, inputs, attrs: attrs ?? {}});
          return x as T;
        });
    slice(x, 0);
    slice(x, 0, null);
    slice(x, 0, 0);
    reverse(x);
    reverse(x, null);
    reverse(x, []);
    maxPool(x, 1, 1, 'valid');
    maxPool(x, 1, 1, 'valid', null);
    maxPool(x, 1, 1, 0, 'floor');
    const keys = ['size', 'size', 'size', 'dims', 'dims', 'dims',
      'dimRoundingMode', 'dimRoundingMode', 'dimRoundingMode'];
    const expected = [
      '{"begin":0}', '{"begin":0,"size":null}', '{"begin":0,"size":0}',
      '{}', '{"dims":null}', '{"dims":[]}',
      '{"filterSize":1,"strides":1,"pad":"valid"}',
      '{"filterSize":1,"strides":1,"pad":"valid","dimRoundingMode":null}',
      '{"filterSize":1,"strides":1,"pad":0,"dimRoundingMode":"floor"}'
    ];
    const names = [Slice, Slice, Slice, 'Reverse', 'Reverse', 'Reverse',
      MaxPool, MaxPool, MaxPool];
    for (let i = 0; i < keys.length; i++) {
      const {name, inputs, attrs} = requiredTestElement(received, i);
      const key = requiredTestElement(keys, i);
      expect(name).toBe(requiredTestElement(names, i));
      expect(inputs).toEqual({x});
      expect(Object.keys(attrs)).toContain(key);
      expect(JSON.stringify(attrs)).toBe(requiredTestElement(expected, i));
    }
    expect(() => maxPool(x, 1, 1, 'valid', 'floor')).toThrowError(/pad must be an integer/);
    expect(dispatch).toHaveBeenCalledTimes(9);
  });

  it('calls the gradient with its receiver without accessing a shadowed call property', () => {
    const x = new Tensor<Rank.R1>([1], 'float32', {}, 704);
    const y = new Tensor<Rank.R1>([1], 'float32', {}, 705);
    const dy = new Tensor<Rank.R1>([1], 'float32', {}, 706);
    const accumulated: {[id: number]: Tensor} = {[y.id]: dy};
    let reads = 0;
    const callbacks: NamedGradientMap = {};
    const callback = function(this: NamedGradientMap) {
      expect(this === callbacks).toBeTrue();
      return dy;
    };
    Object.defineProperty(callback, 'call', {
      get: (): never => { throw new Error('Unexpected call property read'); }
    });
    Object.defineProperty(callbacks, 'x', {get: () => { reads++; return callback; }});
    const node: TapeNode = {id: 1, kernelName: 'ShadowedCall',
      inputs: {x}, outputs: [y], gradient: () => callbacks};
    backpropagateGradients(accumulated, [node], (fn: () => Tensor) => fn(), add);
    expect(reads).toBe(1);
    expect(requiredTestProperty(accumulated, x.id)).toBe(dy);
  });
});


describe('Core gradient and optional dispatch contracts', () => {
  it('retains exact rounding attributes in convolution and pooling wrappers and deferred gradients', () => {
    const x = new Tensor<Rank.R4>([1, 1, 1, 1], 'float32', {}, 801);
    const dy = new Tensor<Rank.R4>([1, 1, 1, 1], 'float32', {}, 802);
    const filter = new Tensor<Rank.R4>([1, 1, 1, 1], 'float32', {}, 803);
    const x3 = new Tensor<Rank.R3>([1, 1, 1], 'float32', {}, 804);
    const x5 = new Tensor<Rank.R5>([1, 1, 1, 1, 1], 'float32', {}, 805);
    const dy5 = new Tensor<Rank.R5>([1, 1, 1, 1, 1], 'float32', {}, 806);
    spyOn(ENGINE, 'startScope');
    spyOn(ENGINE, 'endScope');
    const received: Array<{name: string, inputs: NamedTensorMap|Tensor[], attrs: object}> = [];
    spyOn(ENGINE, 'runKernel').and.callFake(
        <T extends Tensor|Tensor[]>(name: string, inputs: NamedTensorMap|Tensor[],
            attrs: NamedAttrMap = null): T => {
          if (name !== Reshape) {
            received.push({name, inputs, attrs: attrs ?? {}});
          }
          return x as T;
        });
    const modes = new Array<'floor'|null>(3);
    modes[1] = null;
    modes[2] = 'floor';
    const expectedNames = [
      'Conv2D', 'Conv2D', 'Conv2DBackpropInput', 'Conv2DBackpropInput',
      'Conv2DBackpropFilter', 'DepthwiseConv2dNativeBackpropInput',
      'DepthwiseConv2dNativeBackpropFilter', 'AvgPool3DGrad', 'MaxPool3DGrad',
      'MaxPoolGrad', 'AvgPool3DGrad', 'MaxPool3DGrad', 'Conv2D',
      'Conv2DBackpropFilter', 'DepthwiseConv2dNativeBackpropInput',
      'DepthwiseConv2dNativeBackpropFilter'
    ];
    for (const mode of modes) {
      received.length = 0;
      const shape: [number, number, number, number] = [1, 1, 1, 1];
      expect(conv2d(x, filter, 1, 0, 'NHWC', 1, mode)).toBe(x);
      conv1d(x3, x3, 1, 0, 'NWC', 1, mode);
      conv2dTranspose(dy, filter, shape, 1, 0, mode);
      conv2DBackpropInput(shape, dy, filter, 1, 0, 'NHWC', mode);
      conv2DBackpropFilter(x, dy, shape, 1, 0, 'NHWC', mode);
      depthwiseConv2dNativeBackpropInput(shape, dy, filter, 1, 0, 1, mode);
      depthwiseConv2dNativeBackpropFilter(x, dy, shape, 1, 0, 1, mode);
      avgPool3dGrad(dy5, x5, 1, 1, 0, mode);
      maxPool3dGrad(dy5, x5, x5, 1, 1, 0, mode);
      maxPoolGrad(dy, x, x, 1, 1, 0, mode);
      const poolAttrs = {filterSize: 1, strides: 1, pad: 0,
        dataFormat: 'NDHWC', dimRoundingMode: mode};
      const before = received.length;
      const avg = avgPool3DGradConfig.gradFunc(dy5, [x5], poolAttrs);
      const max = maxPool3DGradConfig.gradFunc(dy5, [x5, x5], poolAttrs);
      const conv = conv2DBackpropInputGradConfig.gradFunc(x, [dy, filter],
          {strides: 1, pad: 0, dataFormat: 'NHWC', dimRoundingMode: mode});
      const depth = depthwiseConv2dNativeGradConfig.gradFunc(dy, [x, filter],
          {strides: 1, pad: 0, dilations: 1, dimRoundingMode: mode});
      expect(received.length).toBe(before);
      requiredTestEntry(avg, 'x')();
      requiredTestEntry(max, 'x')();
      requiredTestEntry(conv, 'dy')();
      requiredTestEntry(conv, 'filter')();
      requiredTestEntry(depth, 'x')();
      requiredTestEntry(depth, 'filter')();
      expect(received.map(entry => entry.name)).toEqual(expectedNames);
      expect(requiredTestElement(received, 0).inputs).toEqual({x, filter});
      expect(requiredTestElement(received, 2).inputs).toEqual({dy, filter});
      expect(requiredTestElement(received, 7).inputs).toEqual({dy: dy5, input: x5});
      for (const entry of received) {
        expect(Object.keys(entry.attrs)).toContain('dimRoundingMode');
        expect(Object.getOwnPropertyDescriptor(entry.attrs, 'dimRoundingMode') ?? null).toEqual({value: mode, writable: true, enumerable: true, configurable: true});
      }
    }
    received.length = 0;
    expect(() => conv2d(x, filter, 1, 'valid', 'NHWC', 1, 'floor'))
        .toThrowError(/pad must be an integer/);
    expect(() => avgPool3dGrad(dy5, x5, 1, 1, 'valid', 'floor'))
        .toThrowError(/pad must be an integer/);
    expect(received.length).toBe(0);
  });

  it('keeps batch normalisation kernel operand identity and own absent fields', () => {
    const x = new Tensor<Rank.R4>([1, 1, 1, 1], 'float32', {}, 811);
    const mean = new Tensor<Rank.R1>([1], 'float32', {}, 812);
    const variance = new Tensor<Rank.R1>([1], 'float32', {}, 813);
    const scale = new Tensor<Rank.R1>([1], 'float32', {}, 814);
    const offset = new Tensor<Rank.R1>([1], 'float32', {}, 815);
    spyOn(ENGINE, 'startScope');
    spyOn(ENGINE, 'endScope');
    const received: Array<{inputs: NamedTensorMap|Tensor[], attrs: object}> = [];
    spyOn(ENGINE, 'runKernel').and.callFake(
        <T extends Tensor|Tensor[]>(name: string, inputs: NamedTensorMap|Tensor[],
            attrs: NamedAttrMap = null): T => {
          if (name === 'FusedBatchNorm') {
            received.push({inputs, attrs: attrs ?? {}});
          }
          return x as T;
        });
    batchNorm4d(x, mean, variance);
    batchNorm4d(x, mean, variance, null, null, null);
    batchNorm4d(x, mean, variance, offset, scale, 0);
    expect(received.length).toBe(3);
    const omitted = requiredTestElement(received, 0);
    const explicit = requiredTestElement(received, 1);
    expect(omitted).toEqual(explicit);
    expect(Object.keys(omitted.inputs)).toEqual(['x', 'scale', 'offset', 'mean', 'variance']);
    expect(JSON.stringify(omitted.attrs)).toBe('{"varianceEpsilon":0.001}');
    expect(Object.getOwnPropertyDescriptor(omitted.inputs, 'scale') ?? null).toEqual((Object.getOwnPropertyDescriptor(Object.defineProperty({}, '0', {
        writable: true, enumerable: true, configurable: true
      }), '0') ?? null));
    expect(Object.getOwnPropertyDescriptor(omitted.inputs, 'offset') ?? null).toEqual((Object.getOwnPropertyDescriptor(Object.defineProperty({}, '0', {
        writable: true, enumerable: true, configurable: true
      }), '0') ?? null));
    expect(requiredTestElement(received, 2)).toEqual({
      inputs: {x, scale, offset, mean, variance}, attrs: {varianceEpsilon: 0}
    });
  });

  it('preserves Tile validation order and deferred Cumsum flags', () => {
    const x = new Tensor<Rank.R1>([2], 'float32', {}, 821);
    const dy = new Tensor<Rank.R1>([2], 'float32', {}, 822);
    const reads: string[] = [];
    const attrs = {get reps(): null { reads.push('reps'); return null; }};
    expect(() => tileGradConfig.gradFunc(dy, [], attrs)).toThrowError(/exactly 1 elements/);
    expect(reads).toEqual([]);
    expect(() => tileGradConfig.gradFunc(dy, [x], attrs))
        .toThrowError('Tile gradient requires a numeric repetition vector.');
    expect(reads).toEqual(['reps']);
    expect(() => tileGradConfig.gradFunc(dy, [x], {}))
        .toThrowError('Tile gradient requires a numeric repetition vector.');
    spyOn(ENGINE, 'startScope');
    spyOn(ENGINE, 'endScope');
    const dispatch = spyOn(ENGINE, 'runKernel').and.returnValue(dy);
    const result = cumsumGradConfig.gradFunc(dy, [x], {
      get axis() { reads.push('axis'); return 0; },
      get exclusive() { reads.push('exclusive'); return true; },
      get reverse() { reads.push('reverse'); return false; }
    });
    expect(reads).toEqual(['reps', 'axis', 'exclusive', 'reverse']);
    expect(dispatch).not.toHaveBeenCalled();
    expect(requiredTestEntry(result, 'x')()).toBe(dy);
    expect(dispatch).toHaveBeenCalledOnceWith('Cumsum', {x: dy},
        {axis: 0, exclusive: true, reverse: true});
  });

  it('retains the global engine identity and sparse profile warning text', () => {
    expect(getOrMakeEngine()).toBe(ENGINE);
    const warning = spyOn(console, 'warn');
    expect(checkComputationForErrors<'float32'|'string'>(new Array<string>(1),
        'float32', 'SparseProfile')).toBeTrue();
    expect(warning).toHaveBeenCalledOnceWith("Found undefined in the result of 'SparseProfile'");
  });
});


describe('checked numeric kernel attributes', () => {
  it('preserves zero, signed zero, NaN and array identity', () => {
    const dims = [0, 2, 4];
    expect(Object.is(requireKernelNumber({axis: -0}, 'axis'), -0)).toBeTrue();
    expect(Number.isNaN(requireKernelNumber({axis: NaN}, 'axis'))).toBeTrue();
    expect(requireKernelNumberArray({shape: dims}, 'shape')).toBe(dims);
    expect(() => requireKernelNumber({}, 'axis')).toThrowError(TypeError);
    expect(() => requireKernelNumber({axis: '0'}, 'axis')).toThrowError(TypeError);
    expect(() => requireKernelNumberArray({shape: new Array<number>(1)}, 'shape'))
        .toThrowError(TypeError);
  });

  it('validates rotation vectors and preserves padding pairs', () => {
    const fillValue: [number, number, number] = [0, 1, 2];
    const center: [number, number] = [0, 0.5];
    const rotation = requireRotateAttributes({radians: 0, fillValue, center});
    expect(rotation.fillValue).toBe(fillValue);
    expect(rotation.center).toBe(center);
    expect(() => requireRotateAttributes({radians: 0, fillValue: [1], center: 0}))
        .toThrowError(TypeError);
    const paddings: Array<[number, number]> = [[0, 2], [1, 0]];
    expect(requireMirrorPadAttributes({paddings, mode: 'reflect'}).paddings).toBe(paddings);
    expect(() => requireMirrorPadAttributes({paddings: [[1]], mode: 'reflect'}))
        .toThrowError(TypeError);
    expect(() => requireMirrorPadAttributes({paddings, mode: 'invalid'}))
        .toThrowError(TypeError);
  });
});


describe('heterogeneous ragged kernel input validation', () => {
  it('preserves tensor and array identity and validates entries before execution', () => {
    const tensor: TensorInfo = {dataId: {}, shape: [0], dtype: 'int32'};
    const tensors = [tensor];
    const inputs: NamedTensorInfoMap = {values: tensor};
    Object.defineProperty(inputs, 'splits', {value: tensors, configurable: true});
    expect(requireKernelTensor(inputs, 'values')).toBe(tensor);
    expect(requireKernelTensorList(inputs, 'splits')).toBe(tensors);
    expect(() => requireKernelTensor(inputs, 'missing')).toThrowError(TypeError);
    expect(() => requireKernelTensorList(inputs, 'values')).toThrowError(TypeError);
    Object.defineProperty(inputs, 'splits', {value: new Array<TensorInfo>(1), configurable: true});
    expect(() => requireKernelTensorList(inputs, 'splits')).toThrowError(TypeError);
    Object.defineProperty(inputs, 'splits', {value: [], configurable: true});
    expect(requireKernelTensorList(inputs, 'splits')).toEqual([]);
  });

  it('rejects non-string and sparse partition-type vectors without copying', () => {
    const rowPartitionTypes = ['ROW_SPLITS', 'VALUE_ROWIDS'];
    expect(requireKernelStringArray({rowPartitionTypes}, 'rowPartitionTypes')).toBe(rowPartitionTypes);
    expect(() => requireKernelStringArray({rowPartitionTypes: [0]}, 'rowPartitionTypes'))
        .toThrowError(TypeError);
    expect(() => requireKernelStringArray({rowPartitionTypes: new Array<string>(1)}, 'rowPartitionTypes'))
        .toThrowError(TypeError);
  });
});
