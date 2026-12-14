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

import {test_util as fixtureChecks} from '@tensorflow/tfjs-core';
import {getBinaryCache, MathBackendWebGL} from './backend_webgl';
import {ReduceProgram} from './reduce_gpu';
import {ReshapePackedProgram} from './reshape_packed_gpu';
import {SelectProgram} from './select_gpu';
import {FromPixelsProgram} from './kernels/FromPixels_utils/from_pixels_gpu';
import {FromPixelsPackedProgram} from './kernels/FromPixels_utils/from_pixels_packed_gpu';
import {ConcatPackedProgram} from './concat_packed_gpu';
import {ConcatProgram} from './concat_gpu';
import {TileProgram} from './tile_gpu';
import {TransposePackedProgram} from './transpose_packed_gpu';
import {TransposeProgram} from './transpose_gpu';
import {ReversePackedProgram} from './reverse_packed_gpu';
import {shaderEntry} from './packing_util';
import {requireTextureValues, requireTexture, requireTextureShape, requireWebGL2TextureEnums, TextureData, textureIsPacked, Texture, TextureConfig, PhysicalTextureType, TextureUsage} from './tex_util';
import {computeBytes, TextureManager} from './texture_manager';
import {reshape} from './kernels/Reshape';
import {abs} from './kernels/Abs';
import {neg} from './kernels/Neg';
import {multiply} from './kernels/Multiply';
import {bitwiseAnd} from './kernels/BitwiseAnd';
import {cast} from './kernels/Cast';
import {max} from './kernels/Max';
import {prod} from './kernels/Prod';
import {transpose} from './kernels/Transpose';
import {transposeReductionInput} from './kernels/Transpose_impl';
import {slice} from './kernels/Slice';
import {EncodeMatrixProgram} from './encode_matrix_gpu';
import {SliceProgram} from './slice_gpu';
import {GatherProgram} from './gather_gpu';
import {getUniformLocations, GPGPUProgram, makeShaderKey, requiredCustomUniformLocation, shaderKeyShapeFlags, TensorData} from './gpgpu_math';
import {GPGPUContext, linearSearchLastTrue} from './gpgpu_context';
import {dotify, logicalCoords, logicalCoordsUniform, outputCoordsUniform} from './shader_compiler_util';
import {packedOutputBoundsSource} from './binaryop_packed_gpu';
import {conv2dByMatMul, packedConv2DUniforms, selectConv2DPath} from './kernels/Conv2D_impl';
import {makeShader, samplerCoords, packedBroadcastReturn, ShapeInfo, squeezeInputInfo} from './shader_compiler';
import {logShaderSourceAndInfoLog, getRowsCols, getShapeAs3D, isReshapeFree, getNumericParameter, getNumericTextureParameter, getInt32Parameter, getBooleanParameter, getNumericQueryParameter, getBooleanQueryParameter, requireGLNumber, requireGLBoolean, selectColorBufferExtension} from './webgl_util';
import {backend_util, BackendValues, DataStorage, env, TensorInfo} from '@tensorflow/tfjs-core';
import {makeSelectedIndices, readNonMaxSuppressionInputs} from './kernels/non_max_suppression_util';
import {selectActivationSource} from './activation_source';
import {packedConvColumnSource} from './packed_conv_column';
import {resizeAxisRatio} from './resize_geometry';
import {dispatchResize} from './kernels/resize_dispatch';
import {ResizeBilinearProgram} from './resize_bilinear_gpu';
import {ResizeBilinearPackedProgram} from './resize_bilinear_packed_gpu';
import {ResizeNearestNeighborProgram} from './resize_nearest_neighbor_gpu';
import {PackedNearestProgram} from './resize_nearest_packed_gpu';
import {concat} from './kernels/Concat';
import {pack} from './kernels/Pack';
import {einsum} from './kernels/Einsum';
import {avgPool, avgPoolConfig} from './kernels/AvgPool';
import {maxPool, maxPoolConfig} from './kernels/MaxPool';
import {maxPoolWithArgmaxConfig} from './kernels/MaxPoolWithArgmax';
import {batchNorm, batchNormConfig} from './kernels/BatchNorm';
import {relu, reluConfig} from './kernels/Relu';
import {fill, fillConfig} from './kernels/Fill';
import {linSpace, linSpaceConfig} from './kernels/LinSpace';
import {range, rangeConfig} from './kernels/Range';
import {resizeBilinearGrad, resizeBilinearGradConfig} from './kernels/ResizeBilinearGrad';
import {resizeNearestNeighborGrad, resizeNearestNeighborGradConfig} from './kernels/ResizeNearestNeighborGrad';

describe('pixel shader output geometry', () => {
  it('preserves width, height and zero dimensions in both shader layouts', () => {
    spyOn(env(), 'getNumber').and.returnValue(1);
    const shape = [0, 5, 3];
    const unpacked = new FromPixelsProgram(shape);
    const packed = new FromPixelsPackedProgram(shape);
    expect(unpacked.outputShape).toBe(shape);
    expect(packed.outputShape).toBe(shape);
    expect(unpacked.userCode).toContain('vec2(5.0, 0.0)');
    expect(packed.userCode).toContain('vec2(5.0, 0.0)');
    expect(() => new FromPixelsProgram([2])).toThrowError(/Missing shader entry/);
    expect(() => new FromPixelsPackedProgram([2])).toThrowError(/Missing shader entry/);
  });
});


describe('packed convolution sampling source', () => {
  it('does not emit a sample beyond the filter boundary', () => {
    expect(packedConvColumnSource(4, 4, 1, 0, 1)).toBe('');
    expect(packedConvColumnSource(4, 4, 2, 1, 2)).toBe('');
  });

  it('reuses the adjacent texel for odd padding and unit dilation', () => {
    const code = packedConvColumnSource(2, 4, 1, 1, 1);
    expect(code).toContain('xC2 = vec4(xTexelC0.zw, xTexelC2.xy)');
    expect(code).toContain('xC3 = xTexelC2;');
    expect(code).not.toContain('previous = getX');
  });

  it('samples the previous texel for the first odd-padded column', () => {
    const code = packedConvColumnSource(0, 1, 1, 1, 1);
    expect(code).toContain('xCOffset = xC + 1 - 2;');
    expect(code).toContain('previous = getX');
    expect(code).not.toContain('xC1 =');
  });

  it('uses separate texel reads when dilation prevents sharing', () => {
    const code = packedConvColumnSource(0, 2, 1, 1, 2);
    expect(code).toContain('xCOffset = xC + imod(pads[1], 2) + 2;');
    expect(code).toContain('xCOffset -= 2;');
    expect(code).toContain('xC1 = vec4(previous.zw, xTexelC1.xy)');
  });

  it('retains stride-two odd and even padding paths', () => {
    const odd = packedConvColumnSource(0, 2, 2, 1, 1);
    expect(odd).toContain('xCOffset = xC + 1 - strides[1];');
    expect(odd).toContain('final = getX');
    expect(odd).toContain('xC1 = vec4(xTexelC1.xy, final.xy);');
    const even = packedConvColumnSource(0, 2, 2, 0, 1);
    expect(even).toContain('xCOffset = xC + strides[1];');
    expect(even).toContain('xC1 = vec4(xTexelC0.zw, xTexelC1.zw);');
    expect(even).not.toContain('final = getX');
  });

  it('does not emit an unused second output column for odd filter width', () => {
    expect(packedConvColumnSource(2, 3, 1, 0, 1)).not.toContain('xC3 =');
    expect(packedConvColumnSource(2, 3, 2, 1, 1)).not.toContain('xC3 =');
    expect(packedConvColumnSource(2, 3, 2, 0, 1)).not.toContain('xC3 =');
  });
});

describe('ordered fused activation source', () => {
  it('only evaluates the selected fragment, retaining PReLU precedence', () => {
    const prelu = jasmine.createSpy('prelu').and.returnValue('prelu');
    const leaky = jasmine.createSpy('leaky').and.returnValue('leaky');
    const plain = jasmine.createSpy('plain').and.returnValue('plain');
    expect(selectActivationSource('', true, true, prelu, leaky, plain)).toBe('');
    expect(prelu).not.toHaveBeenCalled();
    expect(leaky).not.toHaveBeenCalled();
    expect(plain).not.toHaveBeenCalled();
    expect(selectActivationSource('a', true, true, prelu, leaky, plain))
        .toBe('prelu');
    expect(prelu).toHaveBeenCalledTimes(1);
    expect(leaky).not.toHaveBeenCalled();
    expect(plain).not.toHaveBeenCalled();
    expect(selectActivationSource('a', false, true, prelu, leaky, plain))
        .toBe('leaky');
    expect(selectActivationSource('a', false, false, prelu, leaky, plain))
        .toBe('plain');
    expect(leaky).toHaveBeenCalledTimes(1);
    expect(plain).toHaveBeenCalledTimes(1);
  });
});

describe('WebGL kernel registration contracts', () => {
  it('retains the distinct pooling and resize registration entry points', () => {
    expect(avgPoolConfig.kernelName).toBe('AvgPool');
    expect(maxPoolConfig.kernelName).toBe('MaxPool');
    expect(avgPoolConfig.kernelFunc).toBe(avgPool);
    expect(maxPoolConfig.kernelFunc).toBe(maxPool);
    expect(resizeBilinearGradConfig.kernelName).toBe('ResizeBilinearGrad');
    expect(resizeNearestNeighborGradConfig.kernelName).toBe('ResizeNearestNeighborGrad');
    expect(resizeBilinearGradConfig.kernelFunc).toBe(resizeBilinearGrad);
    expect(resizeNearestNeighborGradConfig.kernelFunc).toBe(resizeNearestNeighborGrad);
  });

  it('registers attribute-only creation kernels without wrappers', () => {
    expect(fillConfig.kernelName).toBe('Fill');
    expect(fillConfig.backendName).toBe('webgl');
    expect(fillConfig.kernelFunc).toBe(fill);
    expect(linSpaceConfig.kernelName).toBe('LinSpace');
    expect(linSpaceConfig.backendName).toBe('webgl');
    expect(linSpaceConfig.kernelFunc).toBe(linSpace);
    expect(rangeConfig.kernelName).toBe('Range');
    expect(rangeConfig.backendName).toBe('webgl');
    expect(rangeConfig.kernelFunc).toBe(range);
  });

  it('registers named-input and factory kernels without a wrapper', () => {
    expect(batchNormConfig.backendName).toBe('webgl');
    expect(batchNormConfig.kernelName).toBe('FusedBatchNorm');
    expect(batchNormConfig.kernelFunc).toBe(batchNorm);
    expect(reluConfig.backendName).toBe('webgl');
    expect(reluConfig.kernelFunc).toBe(relu);
  });
});

describe('WebGL forward resize geometry', () => {
  it('retains singleton, aligned and unaligned axis ratios', () => {
    expect(resizeAxisRatio(7, 1, true)).toBe(7);
    expect(resizeAxisRatio(7, 4, true)).toBe(2);
    expect(resizeAxisRatio(7, 4, false)).toBe(1.75);
  });

  it('emits matching geometry for packed and unpacked interpolation programs', () => {
    const shape: [number, number, number, number] = [1, 7, 4, 3];
    const bilinear = new ResizeBilinearProgram(shape, 4, 1, true, false);
    const packedBilinear = new ResizeBilinearPackedProgram(shape, 4, 1, true, false);
    const nearest = new ResizeNearestNeighborProgram(shape, 4, 1, true, false);
    const packedNearest = new PackedNearestProgram(shape, 4, 1, true, false);
    [bilinear, packedBilinear, nearest, packedNearest].forEach(program => {
      expect(program.outputShape).toEqual([1, 4, 1, 3]);
      expect(program.userCode).toMatch(
          /effectiveInputOverOutputRatioRC = vec[23]\(\s*2,\s*4(?:,\s*4)?\);/);
    });
    expect(bilinear.userCode).toContain('sourceFloorRC');
    expect(nearest.userCode).toContain('sourceNearestRC');
    expect(packedBilinear.packedOutput).toBe(true);
    expect(packedNearest.packedOutput).toBe(true);
  });
});

describe('WebGL NMS readback and output contract', () => {
  it('reads boxes before scores and retains the selected index vector', () => {
    const boxes: TensorInfo = {dataId: {}, shape: [1, 4], dtype: 'float32'};
    const scores: TensorInfo = {dataId: {}, shape: [1], dtype: 'float32'};
    const boxesVals = new Float32Array([0, 0, 1, 1]);
    const scoresVals = new Float32Array([0.9]);
    const reads: TensorInfo['dataId'][] = [];
    const values = readNonMaxSuppressionInputs(boxes, scores, {
      readSync(dataId) {
        reads.push(dataId);
        return dataId === boxes.dataId ? boxesVals : scoresVals;
      }
    });
    expect(reads).toEqual([boxes.dataId, scores.dataId]);
    expect(values[0]).toBe(boxesVals);
    expect(values[1]).toBe(scoresVals);
    const result = makeSelectedIndices({
      // CG305: The mocked backend implements makeTensorInfo, whose data argument is optional in the production contract.
      //@cg-expect-error
      makeTensorInfo(shape, dtype, data) {
        // CG305: The assertion verifies the exact optional data argument passed by the production call.
        //@cg-expect-error
        expect(data).toEqual(new Int32Array([2, 0]));
        return {dataId: {}, shape, dtype};
      }
    }, [2, 0]);
    expect(result.shape).toEqual([2]);
    expect(result.dtype).toBe('int32');
  });
});

describe('checked WebGL texture dimensions', () => {
  it('preserves vector, matrix, scalar and zero dimensions', () => {
    expect(getRowsCols([0])).toEqual([1, 0]);
    expect(getRowsCols([2, 3, 5])).toEqual([3, 5]);
    expect(getShapeAs3D([])).toEqual([1, 1, 1]);
    expect(getShapeAs3D([2, 3, 5])).toEqual([2, 3, 5]);
    expect(() => getRowsCols([])).toThrowError();
  });
  it('preserves packed reshape decisions for vectors and matrices', () => {
    expect(isReshapeFree([6], [2, 3])).toBe(false);
    expect(isReshapeFree([4], [1, 4])).toBe(true);
    expect(isReshapeFree([4], [6])).toBe(true);
    expect(isReshapeFree([3], [5])).toBe(false);
    expect(isReshapeFree([2, 3], [4, 3])).toBe(true);
    expect(isReshapeFree([2, 3], [2, 4])).toBe(false);
    expect(isReshapeFree([0, 3], [1, 2])).toBe(true);
  });
});

describe('checked packed shader metadata', () => {
  it('preserves rank-one and rank-two reverse coordinates', () => {
    const vector = new ReversePackedProgram([3], [0]);
    expect(vector.outputShape).toEqual([3]);
    expect(vector.userCode).toContain('if(rc + 1 < 3)');
    expect(vector.userCode).not.toContain('undefined');
    const matrix = new ReversePackedProgram([2, 3], [1]);
    expect(matrix.userCode).toContain('rc.y + 1 < 3');
    expect(matrix.userCode).toContain('rc.x + 1 < 2');
    expect(matrix.userCode).not.toContain('undefined');
  });
  it('preserves concatenation offsets and dimensions', () => {
    const program = new ConcatPackedProgram([[2, 3], [2, 4]], 1);
    expect(program.outputShape).toEqual([2, 7]);
    expect(program.userCode).toContain('if (y < 3)');
    expect(program.userCode).toContain('coords.y < 7');
    expect(program.userCode).not.toContain('undefined');
  });
  it('retains symbolic strides and checks missing entries', () => {
    expect(logicalCoordsUniform(['x'], 'shape')).toBe('');
    expect(logicalCoordsUniform(['x', 'y'], 'shape'))
        .toBe('int x = index / shape[1]; int y = index - x * shape[1];');
    expect(shaderEntry([0], 0)).toBe(0);
    expect(shaderEntry([''], 0)).toBe('');
    expect(() => shaderEntry([], 0)).toThrowError();
  });
});

describe('checked WebGL transpose, tile and concatenation geometry', () => {
  it('preserves permutation order and zero dimensions', () => {
    const shape = [2, 0, 3];
    const order = [2, 0, 1];
    const plain = new TransposeProgram(shape, order);
    const packed = new TransposePackedProgram(shape, order);
    expect(plain.outputShape).toEqual([3, 2, 0]);
    expect(packed.outputShape).toEqual([3, 2, 0]);
    expect(plain.userCode).toContain('getA(resRC.y,resRC.z,resRC.x)');
    expect(packed.userCode).not.toContain('undefined');
    expect(shape).toEqual([2, 0, 3]);
    expect(order).toEqual([2, 0, 1]);
    expect(() => new TransposeProgram([2, 3], [1, 2])).toThrowError();
  });
  it('preserves tile and concatenation coordinates and rejects missing repeats', () => {
    const tiled = new TileProgram([2, 3], [2, 1]);
    expect(tiled.outputShape).toEqual([4, 3]);
    expect(tiled.userCode).toContain('imod(resRC.x, 2),imod(resRC.y, 3)');
    expect(() => new TileProgram([2, 3], [2])).toThrowError();
    const concat = new ConcatProgram([[2, 3], [2, 0], [2, 4]]);
    expect(concat.outputShape).toEqual([2, 7]);
    expect(concat.userCode).toContain('getT2(yR, yC-3)');
  });
});


describe('shader key shape discriminators', () => {
  it('preserves packed rank one and unpacked rank two specialisations', () => {
    expect(shaderKeyShapeFlags([5], [2, 4], true)).toEqual({rank1: 'false_true', rank2: '', rank34: ''});
    expect(shaderKeyShapeFlags([1, 3], [1, 3], false)).toEqual({rank1: '', rank2: 'false_true', rank34: ''});
  });
  it('preserves rank three stride matching and scalar fallback', () => {
    expect(shaderKeyShapeFlags([2, 3, 4], [2, 4], false)).toEqual({rank1: '', rank2: '', rank34: 'false_true'});
    expect(shaderKeyShapeFlags([], [1, 1], false)).toEqual({rank1: '', rank2: '', rank34: ''});
    expect(shaderKeyShapeFlags([2, 3, 4], [2, 4], true)).toEqual({rank1: '', rank2: '', rank34: ''});
  });
});


describe('checked WebGL 2 texture constants', () => {
  const constants = {
    R32F: 0x822e, R16F: 0x822d, RGBA16F: 0x881a, RGBA32F: 0x8814,
    RED: 0x1903, HALF_FLOAT: 0x140b, RGBA8: 0x8058
  };
  it('retains the actual context constants and identity', () => {
    expect(requireWebGL2TextureEnums(constants)).toBe(constants);
    expect(requireWebGL2TextureEnums(constants).RGBA32F).toBe(0x8814);
  });
  it('rejects missing and nonnumeric constants', () => {
    expect(() => requireWebGL2TextureEnums({RGBA32F: 0x8814})).toThrowError();
    expect(() => requireWebGL2TextureEnums({...constants, RED: 'red'}))
        .toThrowError();
  });
});

describe('checked WebGL parameter values', () => {
  it('preserves numeric zero and forwards the parameter and target', () => {
    const gl = {
      getParameter: (name: number) => name === 5 ? 0 : 17,
      getTexParameter: (target: number, name: number) => target + name
    };
    expect(getNumericParameter(gl, 5)).toBe(0);
    expect(getNumericParameter(gl, 6)).toBe(17);
    expect(getNumericTextureParameter(gl, 10, 3)).toBe(13);
  });

  it('preserves Int32Array identity and rejects invalid API results', () => {
    const dimensions = new Int32Array([0, 0, 3, 4]);
    expect(getInt32Parameter({getParameter: () => dimensions}, 1))
        .toBe(dimensions);
    expect(() => getNumericParameter({getParameter: () => '4'}, 1))
        .toThrowError(/Expected numeric WebGL parameter/);
    expect(() => getNumericTextureParameter(
        {getTexParameter: () => null}, 2, 1))
        .toThrowError(/Expected numeric WebGL parameter/);
    expect(() => getInt32Parameter({getParameter: () => [0, 0, 3, 4]}, 1))
        .toThrowError(/Expected Int32Array WebGL parameter/);
  });
});

describe('WebGL timer parameter contracts', () => {
  it('preserves zero time and false availability while forwarding query identity', () => {
    const query: WebGLQuery = {};
    const gl = {
      getQueryParameter: (actual: WebGLQuery, name: number) => {
        expect(actual).toBe(query);
        return name === 1 ? 0 : false;
      }
    };
    expect(getNumericQueryParameter(gl, query, 1)).toBe(0);
    expect(getBooleanQueryParameter(gl, query, 2)).toBe(false);
    expect(getBooleanParameter({getParameter: () => true}, 3)).toBe(true);
    expect(requireGLNumber(0, 'time')).toBe(0);
    expect(requireGLBoolean(false, 'available')).toBe(false);
  });

  it('rejects malformed timer values rather than coercing them', () => {
    const query: WebGLQuery = {};
    expect(() => getNumericQueryParameter(
        {getQueryParameter: () => '100'}, query, 1)).toThrowError(/Expected numeric/);
    expect(() => getBooleanQueryParameter(
        {getQueryParameter: () => 1}, query, 2)).toThrowError(/Expected boolean/);
    expect(() => getBooleanParameter({getParameter: () => null}, 3))
        .toThrowError(/Expected boolean/);
  });
});

describe('shared shader broadcast coordinate generation', () => {
  it('keeps scalar, vector and rank-expanded coordinates', () => {
    expect(samplerCoords([], 3, [])).toEqual({
      coordsSnippet: '', unpackedCoordsSnippet: ''
    });
    expect(samplerCoords([1], 1, [0])).toEqual({
      coordsSnippet: 'coords = 0;', unpackedCoordsSnippet: 'coords'
    });
    expect(samplerCoords([1, 3], 3, [0])).toEqual({
      coordsSnippet: 'coords.y = 0;', unpackedCoordsSnippet: 'coords.y, coords.z'
    });
    expect(samplerCoords([1, 1], 2, [0, 1]).coordsSnippet)
        .toBe('coords.x = 0;\ncoords.y = 0;');
  });

  it('preserves all packed scalar, row and column replication branches', () => {
    expect(packedBroadcastReturn(1, 2, 3, 6, []).trim())
        .toBe('return vec4(outputValue.xy, outputValue.xy);');
    expect(packedBroadcastReturn(0, 1, 1, 3, []).trim())
        .toBe('return vec4(outputValue.x, outputValue.x, 0., 0.);');
    expect(packedBroadcastReturn(0, 2, 1, 4, []).trim())
        .toBe('return vec4(outputValue.x);');
    expect(packedBroadcastReturn(2, 2, 4, 8, [0, 1]))
        .toBe('return vec4(outputValue.x);');
    expect(packedBroadcastReturn(2, 2, 4, 8, [0]))
        .toBe('return vec4(outputValue.x, outputValue.y, outputValue.x, outputValue.y);');
    expect(packedBroadcastReturn(2, 2, 4, 8, [1]))
        .toBe('return vec4(outputValue.xx, outputValue.zz);');
    expect(packedBroadcastReturn(2, 2, 4, 4, []))
        .toBe('return outputValue;');
  });
});

describe('checked GPU texture metadata', () => {
  it('rejects unallocated textures without manufacturing a texture', () => {
    const data: TextureData = {shape: [2], dtype: 'float32', refCount: 1};
    expect(() => requireTexture(data)).toThrowError(/not allocated/);
    expect(() => requireTextureShape(data)).toThrowError(/not available/);
  });
  it('retains the original physical shape, including zero dimensions', () => {
    const data: TextureData = {
      shape: [0, 2], dtype: 'float32', refCount: 1, texShape: [0, 2]
    };
    // CG305: The fixture checks identity with the optional physical texture shape field.
    //@cg-expect-error
    expect(requireTextureShape(data)).toBe(data.texShape);
    expect(requireTextureShape(data)).toEqual([0, 2]);
  });
});

describe('shared WebGL coordinate and packed bounds source', () => {
  it('preserves the literal and uniform stride coordinate formulas', () => {
    expect(logicalCoords(['r', 'c'], [3, 4], 'offset'))
        .toBe('int r = offset / 4; int c = offset - r * 4;');
    expect(outputCoordsUniform(
        ['r', 'c'], [3, 4], 'offset'))
        .toBe('int r = offset / outShapeStrides[0]; int c = offset - r * outShapeStrides[0];');
    expect(logicalCoords(['b', 'r', 'c'], [2, 3, 4]))
        .toBe('int b = index / 12; index -= b * 12;int r = index / 4; int c = index - r * 4;');
  });

  it('retains scalar and remainder dot products', () => {
    expect(dotify([], [])).toBe('');
    expect(dotify(['x'], ['y'])).toBe('dot(float(x), float(y))');
    expect(dotify(['a', 'b', 'c', 'd', 'e'], ['f', 'g', 'h', 'i', 'j']))
        .toBe('dot(vec4(a,b,c,d), vec4(f,g,h,i))+dot(float(e), float(j))');
    expect(() => dotify(['a'], [])).toThrowError(/same length/);
  });

  it('selects scalar, vector and rank-expanded bounds', () => {
    expect(packedOutputBoundsSource([], true)).toContain('result.w = 0.;');
    expect(packedOutputBoundsSource([1, 1], false)).not.toContain('getOutputCoords');
    expect(packedOutputBoundsSource([5], false)).toContain('(coords + 1) >= 5');
    expect(packedOutputBoundsSource([5], true)).toContain('(coords + 1) >= outShape');
    expect(packedOutputBoundsSource([2, 3], false)).toContain('>= 3;');
    expect(packedOutputBoundsSource([2, 3], true)).toContain('>= outShape[2 - 1];');
  });
});

describe('shared convolution path precedence', () => {
  it('uses pointwise matmul before evaluating flags and retains packed priority', () => {
    const pointwise = backend_util.computeConv2DInfo(
        [1, 4, 4, 1], [1, 1, 1, 1], 1, 1, 'same');
    const flags = jasmine.createSpy('flags').and.returnValue(true);
    expect(selectConv2DPath(pointwise, true, flags)).toBe('matmul');
    expect(flags).not.toHaveBeenCalled();
    const spatial = backend_util.computeConv2DInfo(
        [1, 4, 4, 1], [3, 3, 1, 1], 1, 1, 'same');
    expect(selectConv2DPath(spatial, true, flags)).toBe('packed');
    expect(flags.calls.count()).toBe(1);
    expect(flags).toHaveBeenCalledWith('WEBGL_EXP_CONV');
    flags.calls.reset();
    expect(selectConv2DPath(spatial, false, flags)).toBe('im2row');
    expect(flags.calls.count()).toBe(1);
    expect(flags).toHaveBeenCalledWith('WEBGL_CONV_IM2COL');
    expect(selectConv2DPath(spatial, true, () => false)).toBe('direct');
    expect(packedConv2DUniforms(spatial)).toEqual([[1, 1], [1, 1], [1, 1], [4, 4]]);
  });
});

describe('WebGL select coordinate generation', () => {
  it('retains vector coordinate syntax and prefixes for broadcast conditions', () => {
    const vector = new SelectProgram(1, [3], 1);
    expect(vector.userCode).toContain('getC(resRC)');
    const matrix = new SelectProgram(1, [2, 3], 2);
    expect(matrix.userCode).toContain('getC(resRC.x)');
    expect(matrix.userCode).toContain('getA(resRC.x,resRC.y)');
    const rankFour = new SelectProgram(3, [2, 3, 4, 5], 4);
    expect(rankFour.userCode).toContain('getC(resRC.x,resRC.y,resRC.z)');
    expect(rankFour.userCode).toContain('getB(resRC.x,resRC.y,resRC.z,resRC.w)');
    expect(() => new SelectProgram(1, [1, 1, 1, 1, 1], 5)).toThrowError(/rank 5/);
  });
});


describe('WebGL shader flag defaults', () => {
  it('preserves scalar and array uniform declarations and independent input copies', () => {
    spyOn(env(), 'getNumber').and.returnValue(1);
    const shape: ShapeInfo = {logicalShape: [1, 2], texShape: [1, 2],
      isUniform: false, isPacked: false, flatOffset: 0};
    const input = {name: 'A', shapeInfo: shape};
    const userCode = 'void main() { setOutput(getAAtOutCoords()); }';
    const source = makeShader([input], shape, {userCode, customUniforms: [
      {name: 'scalarValue', type: 'float'},
      {name: 'zeroSize', type: 'float', arrayIndex: 0},
      {name: 'arrayValue', type: 'int', arrayIndex: 3}
    ]});
    expect(source).toContain('uniform float scalarValue;');
    expect(source).toContain('uniform float zeroSize;');
    expect(source).toContain('uniform int arrayValue[3];');
    const squeezed = [2];
    const copy = squeezeInputInfo(input, squeezed);
    expect(copy.shapeInfo.logicalShape).toBe(squeezed);
    expect(input.shapeInfo.logicalShape).toEqual([1, 2]);
    expect(copy.shapeInfo.texShape).toEqual(shape.texShape);
    expect(copy.shapeInfo.texShape).not.toBe(shape.texShape);
  });
  it('treats omitted program flags like explicit false for source and keys', () => {
    spyOn(env(), 'getNumber').and.returnValue(1);
    const shape: ShapeInfo = {logicalShape: [2], texShape: [1, 2],
      isUniform: false, isPacked: false, flatOffset: 0};
    const inputs = [{name: 'A', shapeInfo: shape}];
    const program = {variableNames: ['A'], outputShape: [2],
      userCode: 'void main() { setOutput(getAAtOutCoords()); }'};
    const disabled = {...program, enableShapeUniforms: false, packedInputs: false};
    const enabled = {...program, enableShapeUniforms: true, packedInputs: false};
    const tensor: TensorData = {shape: [2], isUniform: false,
      texData: {shape: [2], dtype: 'float32', refCount: 1, texShape: [1, 2]}};
    expect(makeShader(inputs, shape, program)).toEqual(makeShader(inputs, shape, disabled));
    expect(makeShaderKey(program, [tensor], tensor)).toEqual(makeShaderKey(disabled, [tensor], tensor));
    expect(makeShader(inputs, shape, enabled)).toContain('uniform int AShape;');
    expect(makeShaderKey(enabled, [tensor], tensor)).not.toEqual(makeShaderKey(disabled, [tensor], tensor));
  });
});


describe('WebGL packing metadata for dispatch', () => {
  it('selects unpacked dispatch for omitted or false packing without mutating storage metadata', () => {
    const data: TextureData = {shape: [2], dtype: 'float32', refCount: 1};
    expect(textureIsPacked(data)).toBe(false);
    expect('isPacked' in data).toBe(false);
    data.isPacked = false;
    expect(textureIsPacked(data)).toBe(false);
    data.isPacked = true;
    expect(textureIsPacked(data)).toBe(true);
  });
});


describe('WebGL 2 colour buffer extension preference', () => {
  it('checks full float first and probes half float only as a fallback', () => {
    const probes: string[] = [];
    const selected = selectColorBufferExtension(name => {
      probes.push(name);
      return true;
    });
    expect(selected).toBe('EXT_color_buffer_float');
    expect(probes).toEqual(['EXT_color_buffer_float']);
    probes.length = 0;
    const fallback = selectColorBufferExtension(name => {
      probes.push(name);
      return name === 'EXT_color_buffer_half_float';
    });
    expect(fallback).toBe('EXT_color_buffer_half_float');
    expect(probes).toEqual(['EXT_color_buffer_float', 'EXT_color_buffer_half_float']);
    probes.length = 0;
    expect(selectColorBufferExtension(name => {
      probes.push(name);
      return false;
    })).toBeNull();
    expect(probes).toEqual(['EXT_color_buffer_float', 'EXT_color_buffer_half_float']);
  });
});


describe('reduction shader identities', () => {
  it('preserves the identity, accumulator and vector type for each reduction', () => {
    const info = {windowSize: 5, batchSize: 2, inSize: 9, outSize: 2};
    const minMax = (op: string) =>
        `${op}(${op}(${op}(minMaxValue[0], minMaxValue[1]), minMaxValue[2]), minMaxValue[3])`;
    const cases: Array<{
      kind: 'all'|'any'|'max'|'min'|'sum'|'prod', identity: string,
      output: string, vector: string
    }> = [
      {kind: 'all', identity: '1.0', output: 'allValue', vector: 'bvec4'},
      {kind: 'any', identity: '0.0', output: 'anyValue', vector: 'bvec4'},
      {kind: 'sum', identity: '0.0', output: 'sumValue', vector: 'vec4'},
      {kind: 'prod', identity: '1.0', output: 'prodValue', vector: 'vec4'},
      {kind: 'min', identity: '1.0 / 1e-20', output: minMax('min'), vector: 'vec4'},
      {kind: 'max', identity: '-1.0 / 1e-20', output: minMax('max'), vector: 'vec4'}
    ];
    for (const {kind, identity, output, vector} of cases) {
      const program = new ReduceProgram(info, kind);
      expect(program.outputShape).toEqual([2, 2]);
      expect(program.userCode).toContain(`initializationValue = ${identity};`);
      expect(program.userCode).toContain(`setOutput(${output});`);
      expect(program.userCode).toContain(`${vector} values = ${vector}(`);
      expect(program.userCode).toContain('inIdx >= 9');
    }
  });
});


describe('WebGL binary cache identity', () => {
  it('reuses the cache for each version without sharing across versions', () => {
    const first = getBinaryCache(1);
    const second = getBinaryCache(2);
    expect(getBinaryCache(1)).toBe(first);
    expect(getBinaryCache(2)).toBe(second);
    expect(first).not.toBe(second);
  });
});


describe('linked WebGL uniform locations', () => {
  it('retains nullable entries and the original shape metadata', () => {
    spyOn(env(), 'getNumber').and.returnValue(2);
    const activeLocation: WebGLUniformLocation = {};
    const gpgpu = jasmine.createSpyObj<GPGPUContext>('gpgpu', ['getUniformLocation']);
    gpgpu.getUniformLocation.and.callFake((_program, name) =>
        name === 'active' ? activeLocation : null);
    const program: GPGPUProgram = {
      variableNames: ['x'], outputShape: [1], userCode: '',
      customUniforms: [{name: 'inactive', type: 'float'}, {name: 'active', type: 'float'}]
    };
    const locations = getUniformLocations(gpgpu, program, {});
    expect(locations.variablesLocations).toEqual([{name: 'x', uniform: null, offset: null}]);
    expect(requiredCustomUniformLocation(locations, 0)).toBeNull();
    expect(requiredCustomUniformLocation(locations, 1)).toBe(activeLocation);
    expect(() => requiredCustomUniformLocation(locations, 2)).toThrowError(/Missing custom uniform location/);
    expect(Object.keys(locations).length).toBe(7);
    expect(locations.outShapeLocation).toBeUndefined();
    expect(() => requiredCustomUniformLocation({infLoc: null, nanLoc: null}, 0))
        .toThrowError(/custom uniform locations are not available/);
    expect(getUniformLocations(gpgpu, {
      variableNames: [], outputShape: [], userCode: ''
    }, {}).customUniformLocations).toEqual([]);
  });
});


describe('WebGL diagnostic and fence contracts', () => {
  it('reports repeated shader errors without retaining regex state', () => {
    const log = spyOn(console, 'log');
    const source = 'first\nsecond\nthird';
    const message = 'ERROR: 0:2: compile failure';
    logShaderSourceAndInfoLog(source, message);
    expect(log.calls.count()).toBe(4);
    expect(log).toHaveBeenCalledWith(message);
    expect(log).toHaveBeenCalledWith('%c 2  second',
        'border:1px solid red; background-color:#e3d2d2; color:#a61717');
    log.calls.reset();
    logShaderSourceAndInfoLog(source, message);
    expect(log.calls.count()).toBe(4);
    expect(log).toHaveBeenCalledWith(message);
  });

  it('prints the original log and source for unavailable line numbers', () => {
    const log = spyOn(console, 'log');
    const source = 'first\nsecond';
    for (const message of ['unrecognised', 'ERROR: 0:0: failure',
                           'ERROR: 0:9: failure']) {
      log.calls.reset();
      logShaderSourceAndInfoLog(source, message);
      expect(log.calls.count()).toBe(2);
      expect(log).toHaveBeenCalledWith(`Couldn't parse line number in error: ${message}`);
      expect(log).toHaveBeenCalledWith(source);
    }
  });

  it('tests fences in order until the first unfinished fence', () => {
    const visited: number[] = [];
    const predicates = [true, true, false, true].map((done, index) => () => {
      visited.push(index);
      return done;
    });
    expect(linearSearchLastTrue(predicates)).toBe(1);
    expect(visited).toEqual([0, 1, 2]);
    expect(linearSearchLastTrue([])).toBe(-1);
    expect(() => linearSearchLastTrue(new Array<() => boolean>(1)))
        .toThrowError(/Missing fence predicate/);
  });
});

describe('WebGL input packing dispatch', () => {
  it('converts packing before considering a reshape and disposes only the conversion', () => {
    const input: TensorInfo = {dataId: {}, dtype: 'float32', shape: [2, 3]};
    const converted: TensorInfo = {dataId: {}, dtype: 'float32', shape: input.shape};
    const storage: TextureData = {shape: [6], dtype: 'float32', refCount: 1, isPacked: true};
    const output: TextureData = {shape: input.shape, dtype: 'float32', refCount: 1, isPacked: false};
    const backend = {
      unpackTensor: jasmine.createSpy('unpackTensor').and.returnValue(converted),
      packTensor: jasmine.createSpy('packTensor').and.returnValue(converted),
      runWebGLProgram: jasmine.createSpy('runWebGLProgram'),
      texData: {get: () => output}
    };
    const temps: TensorInfo[] = [];
    // CG305: Function.call is used to execute a private backend method against a deliberately partial fixture.
    //@cg-expect-error
    const result = MathBackendWebGL.prototype['matchInputPacking'].call(
        backend, input, storage, false, temps);
    expect(backend.unpackTensor).toHaveBeenCalledWith(input);
    expect(backend.unpackTensor).toHaveBeenCalledTimes(1);
    expect(backend.packTensor).not.toHaveBeenCalled();
    expect(backend.runWebGLProgram).not.toHaveBeenCalled();
    expect(temps).toEqual([converted]);
    // CG305: The assertion checks the actual result from the private method invoked through Function.call.
    //@cg-expect-error
    expect(result).toEqual({shape: input.shape, texData: output, isUniform: false});
    expect(input.shape).toEqual([2, 3]);
  });

  it('uses storage coordinates for a packed reshape without mutating the input', () => {
    const input: TensorInfo = {dataId: {}, dtype: 'float32', shape: [2, 3]};
    const storage: TextureData = {shape: [6], dtype: 'float32', refCount: 1, isPacked: true};
    const output: TextureData = {shape: [2, 3], dtype: 'float32', refCount: 1, isPacked: true};
    const converted: TensorInfo = {dataId: {}, dtype: 'float32', shape: [1, 2, 3]};
    spyOn(env(), 'getBool').and.returnValue(false);
    const backend = {
      unpackTensor: jasmine.createSpy('unpackTensor'),
      packTensor: jasmine.createSpy('packTensor'),
      runWebGLProgram(program: GPGPUProgram, inputs: TensorInfo[], dtype: string,
          uniforms: number[][], keepPacked: boolean): TensorInfo {
        expect(program instanceof ReshapePackedProgram).toBe(true);
        expect(program.outputShape).toEqual([1, 2, 3]);
        expect(inputs).toEqual([{dataId: input.dataId, dtype: 'float32', shape: [1, 1, 6]}]);
        expect(dtype).toBe('float32');
        expect(uniforms).toEqual([[1, 1, 6]]);
        expect(keepPacked).toBe(true);
        expect(input.shape).toEqual([2, 3]);
        return converted;
      },
      texData: {get: () => output}
    };
    const temps: TensorInfo[] = [];
    // CG305: Function.call executes the private packed-reshape path on a partial fixture.
    //@cg-expect-error
    const result = MathBackendWebGL.prototype['matchInputPacking'].call(
        backend, input, storage, true, temps);
    expect(backend.unpackTensor).not.toHaveBeenCalled();
    expect(backend.packTensor).not.toHaveBeenCalled();
    expect(temps).toEqual([{dataId: converted.dataId, dtype: 'float32', shape: input.shape}]);
    // CG305: The assertion checks the actual packed-reshape result without replacing the fixture.
    //@cg-expect-error
    expect(result).toEqual({shape: input.shape, texData: output, isUniform: false});
    expect(input.shape).toEqual([2, 3]);
    expect(storage.shape).toEqual([6]);
  });
});

describe('WebGL forward resize dispatch', () => {
  it('preserves packing, input identity and interpolation-specific dtype', () => {
    const images: TensorInfo = {dataId: {}, dtype: 'int32', shape: [1, 2, 3, 1]};
    const size: [number, number] = [4, 1];
    const attrs = {size, alignCorners: true, halfPixelCenters: false};
    const flag = spyOn(env(), 'getBool');
    const runWebGLProgram = jasmine.createSpy('runWebGLProgram').and.returnValue(images);
    const args = {inputs: {images}, attrs, backend: {runWebGLProgram}};
    for (const packed of [false, true]) {
      flag.and.callFake(name => name === 'WEBGL_PACK_IMAGE_OPERATIONS' && packed);
      expect(dispatchResize(args, 'bilinear')).toBe(images);
      // CG305: Jasmine spy call history exposes untyped argument arrays; preserve the dispatched arguments.
      //@cg-expect-error
      const bilinear = runWebGLProgram.calls.mostRecent().args;
      // CG305: The spy assertion checks the actual dispatched program instance.
      //@cg-expect-error
      expect(bilinear[0] instanceof (packed ? ResizeBilinearPackedProgram : ResizeBilinearProgram)).toBe(true);
      // CG305: The spy assertion checks the exact remaining bilinear program arguments.
      //@cg-expect-error
      expect(bilinear.slice(1)).toEqual([[images], 'float32']);
      expect(dispatchResize(args, 'nearest')).toBe(images);
      // CG305: Jasmine spy call history exposes untyped argument arrays for the nearest dispatch.
      //@cg-expect-error
      const nearest = runWebGLProgram.calls.mostRecent().args;
      // CG305: The spy assertion checks the actual nearest program instance.
      //@cg-expect-error
      expect(nearest[0] instanceof (packed ? PackedNearestProgram : ResizeNearestNeighborProgram)).toBe(true);
      // CG305: The spy assertion checks the exact remaining nearest program arguments.
      //@cg-expect-error
      expect(nearest.slice(1)).toEqual([[images], 'int32']);
    }
  });
});

describe('WebGL pointwise matmul paths', () => {
  for (const variant of ['ordinary NHWC', 'packed NHWC', 'ordinary NCHW']) {
    const packed = variant === 'packed NHWC';
    const channelsFirst = variant === 'ordinary NCHW';
    it('restores logical shape and balances temporary references: ' + variant, () => {
      spyOn(env(), 'getNumber').and.returnValue(2);
      const x: TensorInfo = {dataId: {}, dtype: 'float32', shape: channelsFirst ? [1, 2, 1, 3] : [1, 1, 3, 2]};
      const filter: TensorInfo = {dataId: {}, dtype: 'float32', shape: channelsFirst ? [1, 1, 2, 1] : [1, 1, 2, 2]};
      const originalShape = x.shape.slice();
      const textureData: TextureData = {
        shape: originalShape, dtype: 'float32', refCount: 1, isPacked: packed,
        texture: packed ? {texture: {}, texShape: [1, 2]} : null
      };
      const filterData: TextureData = {
        shape: filter.shape, dtype: 'float32', refCount: 1, isPacked: false
      };
      const outputId = {};
      const storage = new Map<TensorInfo['dataId'], TextureData>([
        [x.dataId, textureData], [filter.dataId, filterData]
      ]);
      const lookup = (id: TensorInfo['dataId']): TextureData => {
        const data = storage.get(id) ?? null;
        if (data == null) {
          throw new Error('Unexpected tensor storage lookup');
        }
        return data;
      };
      const incRef = (id: TensorInfo['dataId']): void => { lookup(id).refCount++; };
      const dispose = (tensor: TensorInfo): void => { lookup(tensor.dataId).refCount--; };
      const calls: number[][] = [];
      const run = (program: GPGPUProgram, inputs: TensorInfo[]): TensorInfo => {
        calls.push(program.outputShape.slice());
        expect(inputs.map(input => input.shape)).toEqual(channelsFirst ?
            [[1, 2, 1], [1, 2, 3]] : [[1, packed ? 4 : 3, 2], [1, 2, 2]]);
        expect(textureData.shape).toEqual(packed ? [1, 1, 4, 2] : originalShape);
        storage.set(outputId, {
          shape: program.outputShape.slice(), dtype: 'float32',
          refCount: 1, isPacked: true
        });
        return {dataId: outputId, shape: program.outputShape.slice(), dtype: 'float32'};
      };
      // This fixture exercises the real reshape, matmul and identity dispatch
      // against only the storage/dispatch methods used by those operations.
      const texData = jasmine.createSpyObj<DataStorage<TextureData>>('pointwise storage', ['get']);
      texData.get.and.callFake(lookup);
      const backend = jasmine.createSpyObj<MathBackendWebGL>(
          'pointwise backend', ['incRef', 'disposeIntermediateTensorInfo', 'runWebGLProgram'],
          {texData});
      backend.incRef.and.callFake(incRef);
      backend.disposeIntermediateTensorInfo.and.callFake(dispose);
      backend.runWebGLProgram.and.callFake(run);
      const convInfo = backend_util.computeConv2DInfo(
          x.shape as [number, number, number, number],
          filter.shape as [number, number, number, number], 1, 1,
          'valid', null, false, channelsFirst ? 'channelsFirst' : 'channelsLast');
      const result = conv2dByMatMul({x, filter, convInfo, backend});
      expect(calls).toEqual([channelsFirst ? [1, 1, 3] : [1, packed ? 4 : 3, 2]]);
      expect(result.dataId).toBe(outputId);
      expect(result.shape).toEqual(channelsFirst ? [1, 1, 1, 3] : originalShape);
      expect(textureData.shape).toBe(originalShape);
      expect(textureData.refCount).toBe(1);
      expect(filterData.refCount).toBe(1);
      expect(lookup(outputId).refCount).toBe(1);
      dispose(result);
      expect(lookup(outputId).refCount).toBe(0);
    });
  }
});


describe('WebGL ordered kernel attribute boundary', () => {
  it('reports missing attributes before invoking backend storage', () => {
    const backend = jasmine.createSpyObj<MathBackendWebGL>('ordered backend', ['readSync']);
    expect(Reflect.setPrototypeOf(backend, MathBackendWebGL.prototype)).toBeTrue();
    expect(() => concat({inputs: {}, backend}))
        .toThrowError('Concat requires a number axis attribute.');
    expect(() => pack({inputs: {}, backend}))
        .toThrowError('Pack requires a number axis attribute.');
    expect(() => einsum({inputs: {}, backend}))
        .toThrowError('Einsum requires a string equation attribute.');
    expect(backend.readSync).not.toHaveBeenCalled();
  });
});


describe('WebGL texture ownership and format accounting', () => {
  const config: TextureConfig = {
    internalFormatFloat: 0x822e, textureFormatFloat: 0x1903,
    internalFormatPackedHalfFloat: 0x881a, internalFormatHalfFloat: 0x822d,
    internalFormatPackedFloat: 0x8814, downloadTextureFormat: 0x8058,
    downloadUnpackNumChannels: 4, defaultNumChannels: 1,
    textureTypeHalfFloat: 0x140b, textureTypeFloat: 0x1406
  };
  function context() {
    return jasmine.createSpyObj<WebGLRenderingContext & {
      R32F: number; R16F: number; RGBA32F: number; RGBA16F: number; RGBA8: number;
    }>('GL2 constants', [], {
      R32F: 0x822e, R16F: 0x822d, RGBA32F: 0x8814, RGBA16F: 0x881a,
      RGBA: 0x1908, RGBA8: 0x8058
    });
  }

  it('accounts for each physical format and keeps WebGL1 RGBA fallback', () => {
    const gl = context();
    const shape: [number, number] = [3, 5];
    expect(computeBytes(shape, PhysicalTextureType.UNPACKED_FLOAT32, gl, config, false)).toBe(60);
    expect(computeBytes(shape, PhysicalTextureType.UNPACKED_FLOAT16, gl, config, false)).toBe(30);
    expect(computeBytes(shape, PhysicalTextureType.PACKED_2X2_FLOAT32, gl, config, true)).toBe(96);
    expect(computeBytes(shape, PhysicalTextureType.PACKED_2X2_FLOAT16, gl, config, true)).toBe(48);
    expect(computeBytes(shape, PhysicalTextureType.PACKED_4X1_UNSIGNED_BYTE, gl, config, false)).toBe(60);
    const gl1 = jasmine.createSpyObj<WebGLRenderingContext>('GL1 constants', [], {RGBA: 0x1908});
    expect(computeBytes(shape, PhysicalTextureType.UNPACKED_FLOAT16, gl1,
        {...config, internalFormatHalfFloat: gl1.RGBA}, false)).toBe(240);
    expect(() => computeBytes(shape, PhysicalTextureType.UNPACKED_FLOAT32, gl1, config, false))
        .toThrowError(/Unknown internal format/);
  });

  it('reuses released textures in order and deletes only owned resources', () => {
    spyOn(env(), 'getBool').and.returnValue(true);
    const threshold = spyOn(env(), 'getNumber').and.returnValue(-1);
    const a: Texture = {texture: {}, texShape: [2, 2]};
    const b: Texture = {texture: {}, texShape: [2, 2]};
    const gpgpu = jasmine.createSpyObj<GPGPUContext>('texture context',
        ['createFloat32MatrixTexture', 'deleteMatrixTexture'], {gl: context(), textureConfig: config});
    gpgpu.createFloat32MatrixTexture.and.returnValues(a, b);
    const manager = new TextureManager(gpgpu);
    expect(manager.acquireTexture([2, 2], TextureUsage.RENDER, false)).toBe(a);
    expect(manager.acquireTexture([2, 2], TextureUsage.RENDER, false)).toBe(b);
    expect(manager.numBytesAllocated).toBe(32);
    manager.releaseTexture(a, [2, 2], TextureUsage.RENDER, false);
    manager.releaseTexture(b, [2, 2], TextureUsage.RENDER, false);
    expect(manager.getNumFreeTextures()).toBe(2);
    expect(manager.numBytesFree).toBe(32);
    const recycled = manager.acquireTexture([2, 2], TextureUsage.RENDER, false);
    expect(recycled).toBe(b);
    expect(manager.numBytesFree).toBe(16);
    expect(manager.getNumUsedTextures()).toBe(1);
    threshold.and.returnValue(0);
    manager.releaseTexture(recycled, [2, 2], TextureUsage.RENDER, false);
    expect(gpgpu.deleteMatrixTexture).toHaveBeenCalledOnceWith(b.texture);
    expect(manager.numBytesAllocated).toBe(16);
    manager.dispose();
    manager.dispose();
    expect(gpgpu.deleteMatrixTexture.calls.count()).toBe(2);
    expect(gpgpu.deleteMatrixTexture).toHaveBeenCalledWith(a.texture);
    expect(manager.numBytesAllocated).toBe(0);
    expect(manager.numBytesFree).toBe(0);
    expect(manager.getNumUsedTextures()).toBe(0);
  });
});

describe('WebGL slice and reshape storage views', () => {
  it('retains shallow slice offsets, original ownership and CPU string fallback', () => {
    const source: TensorInfo = {dataId: {}, shape: [6], dtype: 'float32'};
    const original: TextureData = {shape: source.shape, dtype: source.dtype, refCount: 1,
      texture: {texture: {}, texShape: [1, 6]}};
    const storage = new Map<TensorInfo['dataId'], TextureData>([[source.dataId, original]]);
    const lookup = (id: TensorInfo['dataId']): TextureData => {
      const data = storage.get(id) ?? null;
      if (data == null) { throw new Error('Missing storage fixture'); }
      return data;
    };
    const texData = jasmine.createSpyObj<DataStorage<TextureData>>('slice storage', ['get']);
    texData.get.and.callFake(lookup);
    const dataRefCount = new Map<TensorInfo['dataId'], number>([[source.dataId, 0]]);
    const backend = jasmine.createSpyObj<MathBackendWebGL>('slice backend',
        ['makeTensorInfo', 'shouldExecuteOnCPU', 'uploadToGPU', 'runWebGLProgram'], {texData, dataRefCount});
    const created: Array<{shape: number[], dtype: string, values: object|null}> = [];
    backend.makeTensorInfo.and.callFake((shape, dtype, values: BackendValues|string[]|null = null) => {
      const t: TensorInfo = {dataId: {}, shape, dtype};
      storage.set(t.dataId, {shape, dtype, refCount: 1});
      created.push({shape, dtype, values});
      return t;
    });
    backend.shouldExecuteOnCPU.and.returnValue(false);
    const first = slice({inputs: {x: source}, backend, attrs: {begin: [1], size: [4]}});
    const second = slice({inputs: {x: first}, backend, attrs: {begin: [2], size: [2]}});
    expect(fixtureChecks.requiredTestProperty(lookup(first.dataId), "slice")).toEqual({flatOffset: 1, origDataId: source.dataId});
    expect(fixtureChecks.requiredTestProperty(lookup(second.dataId), "slice")).toEqual({flatOffset: 3, origDataId: source.dataId});
    expect(fixtureChecks.requiredTestProperty(lookup(second.dataId), 'texture'))
        .toBe(fixtureChecks.requiredTestProperty(original, 'texture'));
    expect((dataRefCount.get(source.dataId) ?? null)).toBe(3);
    expect(original.shape).toBe(source.shape);
    expect(backend.runWebGLProgram).not.toHaveBeenCalled();
    const strings: TensorInfo = {dataId: {}, shape: [2], dtype: 'string'};
    storage.set(strings.dataId, {shape: strings.shape, dtype: 'string', refCount: 1,
      values: [new Uint8Array([65]), new Uint8Array([66])]});
    slice({inputs: {x: strings}, backend, attrs: {begin: [1], size: [1]}});
    expect(created.slice(-1)).toEqual([{shape: [1], dtype: 'string', values: [new Uint8Array([66])]}]);
    expect(backend.uploadToGPU.calls.count()).toBe(2);
  });

  it('keeps omitted texture distinct from explicit null in packed reshape', () => {
    const x: TensorInfo = {dataId: {}, shape: [6], dtype: 'int32'};
    const shape = [2, 3];
    const storage: TextureData = {shape, dtype: x.dtype, refCount: 1, isPacked: true};
    const texData = jasmine.createSpyObj<DataStorage<TextureData>>('reshape storage', ['get']);
    texData.get.and.returnValue(storage);
    const backend = jasmine.createSpyObj<MathBackendWebGL>('reshape backend',
        ['incRef', 'runWebGLProgram'], {texData});
    const output: TensorInfo = {dataId: {}, dtype: x.dtype, shape: [1, 2, 3]};
    backend.runWebGLProgram.and.returnValue(output);
    const args = {inputs: {x}, backend, attrs: {shape}};
    expect(reshape(args)).toEqual({dataId: x.dataId, shape, dtype: x.dtype});
    expect(backend.incRef).toHaveBeenCalledOnceWith(x.dataId);
    expect(backend.runWebGLProgram).not.toHaveBeenCalled();
    storage.texture = null;
    expect(reshape(args)).toEqual({dataId: output.dataId, shape, dtype: x.dtype});
    expect(backend.runWebGLProgram.calls.count()).toBe(1);
    expect(backend.incRef.calls.count()).toBe(1);
    expect(storage.shape).toBe(shape);
    expect(x.shape).toEqual([6]);
  });
});

describe('WebGL indexed shader source contracts', () => {
  it('keeps channel order, rounding and legacy invalid-channel source', () => {
    spyOn(env(), 'getNumber').and.returnValue(2);
    spyOn(env(), 'getBool').and.returnValue(false);
    const program = new EncodeMatrixProgram([1, 2, 3], true, 'BAR');
    expect(program.userCode).toContain('if(offset == 0)');
    expect(program.userCode).toContain('result = values[2]');
    expect(program.userCode).toContain('result = values[3]');
    expect(program.userCode).toContain('result = values[0]');
    expect(program.userCode).toContain('floor(result * 255. + 0.5)');
    expect(new EncodeMatrixProgram([1, 1, 1], false, '?').userCode)
        .toContain('result = values[undefined]');
    expect(new SliceProgram([2, 3]).userCode).toContain('sourceLoc.y = start[1] + coords.y');
    expect(new GatherProgram([1, 2, 3, 4], [1, 2, 3, 4]).userCode)
        .toContain('getA(resRC.x,resRC.y,index,resRC.w)');
  });
});

describe('WebGL required pooling attribute dispatch', () => {
  it('retains the value and index program ordering and output geometry', () => {
    const backend = jasmine.createSpyObj<MathBackendWebGL>(
        'pool pair backend', ['runWebGLProgram']);
    const x: TensorInfo = {dataId: {}, shape: [2, 2, 2, 1], dtype: 'float32'};
    const outputs: TensorInfo[] = [];
    backend.runWebGLProgram.and.callFake((program, inputs, dtype) => {
      expect(program.outputShape).toEqual([2, 1, 1, 1]);
      expect(inputs).toEqual([x]);
      expect(dtype).toBe('float32');
      const result: TensorInfo = {dataId: {}, shape: program.outputShape, dtype};
      outputs.push(result);
      return result;
    });
    const pair = maxPoolWithArgmaxConfig.kernelFunc({
      inputs: {x}, backend,
      attrs: {filterSize: 2, strides: 2, pad: 'valid', includeBatchInIndex: true}
    });
    expect(pair).toEqual(outputs);
    expect(outputs.length).toBe(2);
    expect(backend.runWebGLProgram).toHaveBeenCalledTimes(2);
  });
});

describe('WebGL CPU-forwarded payload contract', () => {
  it('retains exact numeric and encoded storage identity, including empty values', () => {
    const data: TextureData = {shape: [3], dtype: 'float32', refCount: 1};
    expect(() => requireTextureValues(data)).toThrowError(/CPU tensor values/);
    data.values = null;
    expect(() => requireTextureValues(data)).toThrowError(/CPU tensor values/);
    const numeric = new Float32Array([0, -0, NaN]);
    data.values = numeric;
    expect(requireTextureValues(data)).toBe(numeric);
    const empty = new Int32Array(0);
    data.values = empty;
    expect(requireTextureValues(data)).toBe(empty);
    const encoded = [new Uint8Array(0), new Uint8Array([65])];
    data.values = encoded;
    expect(requireTextureValues(data)).toBe(encoded);
  });

  it('forwards original storage through unary, binary, reduction and transpose kernels', () => {
    spyOn(env(), 'getBool').and.returnValue(false);
    spyOn(env(), 'getNumber').and.returnValue(2);
    const storage = new Map<TensorInfo['dataId'], TextureData>();
    const lookup = (id: TensorInfo['dataId']): TextureData => {
      const data = storage.get(id) ?? null;
      if (data == null) { throw new Error('Missing storage fixture'); }
      return data;
    };
    const texData = jasmine.createSpyObj<DataStorage<TextureData>>('storage', ['get']);
    texData.get.and.callFake(lookup);
    const backend = jasmine.createSpyObj<MathBackendWebGL>('CPU forwarding backend',
        ['shouldExecuteOnCPU', 'makeTensorInfo', 'runWebGLProgram',
          'disposeIntermediateTensorInfo'], {texData});
    backend.shouldExecuteOnCPU.and.returnValue(true);
    backend.makeTensorInfo.and.callFake((shape, dtype, values: BackendValues|string[]|null = null) => {
      if (Array.isArray(values)) {
        throw new Error('Numeric-only storage fixture cannot accept string arrays.');
      }
      const info: TensorInfo = {dataId: {}, shape, dtype};
      storage.set(info.dataId, {shape, dtype, values, refCount: 1});
      return info;
    });
    expect(() => backend.makeTensorInfo([1], 'string', ['test']))
        .toThrowError(/Numeric-only storage fixture/);
    const input = new Float32Array([-2, 0, 3, 4]);
    const x = backend.makeTensorInfo([2, 2], 'float32', input);
    expect(requireTextureValues(lookup(x.dataId))).toBe(input);
    const b = backend.makeTensorInfo([2, 2], 'float32', new Float32Array([2, 3, 4, 5]));
    const resultValues = (info: TensorInfo) => Array.from(
        backend_util.numericStorage(requireTextureValues(lookup(info.dataId))));
    expect(resultValues(abs({inputs: {x}, backend}))).toEqual([2, 0, 3, 4]);
    expect(resultValues(neg({inputs: {x}, backend}))).toEqual([2, -0, -3, -4]);
    expect(resultValues(multiply({inputs: {a: x, b}, backend}))).toEqual([-4, 0, 12, 20]);
    expect(resultValues(max({inputs: {x}, backend,
      attrs: {reductionIndices: [1], keepDims: false}}))).toEqual([0, 4]);
    expect(resultValues(prod({inputs: {x}, backend,
      attrs: {axis: [1], keepDims: false}}))).toEqual([-0, 12]);
    expect(resultValues(transpose({inputs: {x}, backend, attrs: {perm: [1, 0]}})))
        .toEqual([-2, 3, 0, 4]);
    expect(resultValues(transposeReductionInput(x, [1, 0], backend, true)))
        .toEqual([-2, 3, 0, 4]);
    expect(resultValues(cast({inputs: {x}, backend, attrs: {dtype: 'int32'}})))
        .toEqual([-2, 0, 3, 4]);
    const i = backend.makeTensorInfo([2], 'int32', new Int32Array([3, 6]));
    const j = backend.makeTensorInfo([2], 'int32', new Int32Array([1, 3]));
    expect(resultValues(bitwiseAnd({inputs: {a: i, b: j}, backend}))).toEqual([1, 2]);
    expect(resultValues(x)).toEqual([-2, 0, 3, 4]);
    expect(backend.runWebGLProgram).not.toHaveBeenCalled();
    lookup(b.dataId).values = null;
    expect(() => multiply({inputs: {a: x, b}, backend})).toThrowError(/CPU tensor values/);
  });
});
