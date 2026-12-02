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
import {ENGINE} from '../engine';
import {Add, All, Any, Asinh, Atan2, BatchMatMul, Bincount, Ceil, DenseBincount, Equal, FFT, FloorDiv, Greater, Identity, IFFT, Imag, LogicalAnd, LogicalNot, LogicalOr, Maximum, Minimum, Mod, Multiply, Pow, Real, RealDiv, Relu, SquaredDifference, Sub} from '../kernel_names';
import {Tensor} from '../tensor';
import {Rank} from '../types';

import {add} from './add';
import {all} from './all';
import {any} from './any';
import {asinh} from './asinh';
import {atan2} from './atan2';
import {div} from './div';
import {floorDiv} from './floorDiv';
import {matMul} from './mat_mul';
import {mod} from './mod';
import {pow} from './pow';
import {squaredDifference} from './squared_difference';
import {ceil} from './ceil';
import {clone} from './clone';
import {equal} from './equal';
import {greater} from './greater';
import {imag} from './imag';
import {logicalAnd} from './logical_and';
import {logicalNot} from './logical_not';
import {logicalOr} from './logical_or';
import {logicalXor} from './logical_xor';
import {bincount} from './bincount';
import {denseBincount} from './dense_bincount';
import {maximum} from './maximum';
import {minimum} from './minimum';
import {mul} from './mul';
import {real} from './real';
import {relu} from './relu';
import {sub} from './sub';
import {fft} from './spectral/fft';
import {ifft} from './spectral/ifft';

describe('unary operation dispatch contracts', () => {
  const float = new Tensor<Rank.R1>([1], 'float32', {}, 0);
  const integer = new Tensor<Rank.R1>([1], 'int32', {}, 1);
  const string = new Tensor<Rank.R1>([1], 'string', {}, 2);

  let runKernelSpy: jasmine.Spy<typeof ENGINE.runKernel>;

  beforeEach(() => {
    spyOn(ENGINE, 'startScope');
    spyOn(ENGINE, 'endScope');
    runKernelSpy = spyOn(ENGINE, 'runKernel').and.returnValue(float);
  });

  it('retains operation identity, input name and scope for numeric kernels', () => {
    expect(asinh(integer)).toBe(float);
    expect(ENGINE.startScope).toHaveBeenCalledWith('asinh__op');
    expect(ENGINE.runKernel).toHaveBeenCalledWith(Asinh, {x: integer});
    expect(relu(integer)).toBe(float);
    expect(ENGINE.startScope).toHaveBeenCalledWith('relu__op');
    expect(ENGINE.runKernel).toHaveBeenCalledWith(Relu, {x: integer});
  });

  it('preserves the float32 requirement and failure scope', () => {
    expect(ceil(float)).toBe(float);
    expect(ENGINE.runKernel).toHaveBeenCalledWith(Ceil, {x: float});
    expect(() => ceil(integer)).toThrowError(
        "Argument 'x' passed to 'ceil' must be float32 tensor, but got int32 tensor");
    expect(ENGINE.endScope).toHaveBeenCalledWith(null);
  });

  it('allows string tensors for identity but not numeric operations', () => {
    expect(clone(string)).toBe(float);
    expect(ENGINE.runKernel).toHaveBeenCalledWith(Identity, {x: string});
    expect(() => relu(string)).toThrowError(
        "Argument 'x' passed to 'relu' must be numeric tensor, but got string tensor");
  });

  it('preserves the input key and diagnostic argument for complex components', () => {
    expect(imag(float)).toBe(float);
    expect(ENGINE.runKernel).toHaveBeenCalledWith(Imag, {input: float});
    expect(real(float)).toBe(float);
    expect(ENGINE.runKernel).toHaveBeenCalledWith(Real, {input: float});
    expect(() => imag(string)).toThrowError(
        "Argument 'input' passed to 'imag' must be numeric tensor, but got string tensor");
  });

  it('preserves Fourier kernel identity, complex input and scope', () => {
    const complex = new Tensor<Rank.R1>([1], 'complex64', {}, 22);
    expect(fft(complex)).toBe(float);
    expect(ENGINE.startScope).toHaveBeenCalledWith('fft__op');
    expect(ENGINE.runKernel).toHaveBeenCalledWith(FFT, {input: complex});
    expect(ifft(complex)).toBe(float);
    expect(ENGINE.startScope).toHaveBeenCalledWith('ifft__op');
    expect(ENGINE.runKernel).toHaveBeenCalledWith(IFFT, {input: complex});
    expect(() => fft(float)).toThrowError(
        'The dtype for tf.spectral.fft() must be complex64 but got float32.');
    expect(() => ifft(integer)).toThrowError(
        'The dtype for tf.spectral.ifft() must be complex64 but got int32.');
  });

  it('retains distinct binary kernel identities and operand order', () => {
    const right = new Tensor<Rank.R1>([1], 'float32', {}, 3);
    expect(add(float, right)).toBe(float);
    expect(ENGINE.runKernel).toHaveBeenCalledWith(Add, {a: float, b: right});
    expect(sub(float, right)).toBe(float);
    expect(ENGINE.runKernel).toHaveBeenCalledWith(Sub, {a: float, b: right});
    expect(mul(float, right)).toBe(float);
    expect(ENGINE.runKernel).toHaveBeenCalledWith(Multiply, {a: float, b: right});
  });

  it('retains arithmetic dispatch, operand order and diagnostic names', () => {
    const right = new Tensor<Rank.R1>([1], 'float32', {}, 9);
    expect(floorDiv(float, right)).toBe(float);
    expect(ENGINE.runKernel).toHaveBeenCalledWith(FloorDiv, {a: float, b: right});
    expect(div(float, right)).toBe(float);
    expect(ENGINE.runKernel).toHaveBeenCalledWith(RealDiv, {a: float, b: right}, {});
    expect(div(integer, integer)).toBe(float);
    expect(ENGINE.runKernel).toHaveBeenCalledWith(FloorDiv, {a: integer, b: integer});
    expect(atan2(float, right)).toBe(float);
    expect(ENGINE.runKernel).toHaveBeenCalledWith(Atan2, {a: float, b: right});
    expect(mod(float, right)).toBe(float);
    expect(ENGINE.runKernel).toHaveBeenCalledWith(Mod, {a: float, b: right});
    expect(pow(float, right)).toBe(float);
    expect(ENGINE.runKernel).toHaveBeenCalledWith(Pow, {a: float, b: right});
    expect(squaredDifference(float, right)).toBe(float);
    expect(ENGINE.runKernel).toHaveBeenCalledWith(SquaredDifference, {a: float, b: right}, {});
    expect(() => pow(float, string)).toThrowError(/Argument 'exp' passed to 'pow'/);
    expect(() => mod(string, right)).toThrowError(/Argument 'a' passed to 'mod'/);
    const matrix = new Tensor<Rank.R2>([1, 1], 'float32', {}, 10);
    matMul(matrix, matrix, true, false);
    expect(ENGINE.runKernel).toHaveBeenCalledWith(
        BatchMatMul, {a: matrix, b: matrix}, {transposeA: true, transposeB: false});
  });

  it('retains string comparison and broadcast validation', () => {
    expect(equal(string, string)).toBe(float);
    expect(ENGINE.runKernel).toHaveBeenCalledWith(Equal, {a: string, b: string});
    expect(greater(float, float)).toBe(float);
    expect(ENGINE.runKernel).toHaveBeenCalledWith(Greater, {a: float, b: float});
    const left = new Tensor<Rank.R1>([2], 'float32', {}, 4);
    const right = new Tensor<Rank.R1>([3], 'float32', {}, 5);
    expect(() => equal(left, right)).toThrowError();
  });

  it('retains boolean reduction axes and distinct logical kernels', () => {
    const bool = new Tensor<Rank.R1>([1], 'bool', {}, 6);
    expect(all(bool, 0, true)).toBe(float);
    expect(ENGINE.runKernel).toHaveBeenCalledWith(All, {x: bool}, {axis: 0, keepDims: true});
    expect(any(bool, [0], false)).toBe(float);
    expect(ENGINE.runKernel).toHaveBeenCalledWith(Any, {x: bool}, {axis: [0], keepDims: false});
    expect(logicalNot(bool)).toBe(float);
    expect(ENGINE.runKernel).toHaveBeenCalledWith(LogicalNot, {x: bool});
  });

  it('preserves logical operand validation, kernel identities and XOR composition', () => {
    const left = new Tensor<Rank.R1>([2], 'bool', {}, 31);
    const right = new Tensor<Rank.R1>([1], 'bool', {}, 32);
    const result = new Tensor<Rank.R1>([2], 'bool', {}, 33);
    runKernelSpy.and.returnValue(result);
    expect(logicalAnd(left, right)).toBe(result);
    expect(ENGINE.runKernel).toHaveBeenCalledWith(LogicalAnd, {a: left, b: right});
    expect(logicalOr(left, right)).toBe(result);
    expect(ENGINE.runKernel).toHaveBeenCalledWith(LogicalOr, {a: left, b: right});
    expect(logicalXor(left, right)).toBe(result);
    expect(ENGINE.runKernel).toHaveBeenCalledWith(LogicalNot, {x: result});
    expect(ENGINE.runKernel).toHaveBeenCalledWith(LogicalAnd, {a: result, b: result});
    expect(() => logicalXor(left, float)).toThrowError(/Argument 'b' passed to 'logicalXor'/);
    const incompatible = new Tensor<Rank.R1>([3], 'bool', {}, 34);
    expect(() => logicalOr(left, incompatible)).toThrowError();
  });

  it('preserves counting dispatch attributes and operand validation', () => {
    const weights = new Tensor<Rank.R1>([0], 'float32', {}, 35);
    expect(bincount(integer, weights, 0)).toBe(float);
    expect(ENGINE.runKernel).toHaveBeenCalledWith(Bincount, {x: integer, weights}, {size: 0});
    expect(denseBincount(integer, weights, 2, true)).toBe(float);
    expect(ENGINE.runKernel).toHaveBeenCalledWith(DenseBincount, {x: integer, weights}, {size: 2, binaryOutput: true});
    expect(denseBincount(integer, weights, 2)).toBe(float);
    expect(ENGINE.runKernel).toHaveBeenCalledWith(DenseBincount, {x: integer, weights}, {size: 2, binaryOutput: false});
    expect(() => bincount(float, weights, -1)).toThrowError(/input dtype must be int32/);
  });

  it('keeps extrema identities and rejects invalid broadcast shapes', () => {
    expect(maximum(float, float)).toBe(float);
    expect(ENGINE.runKernel).toHaveBeenCalledWith(Maximum, {a: float, b: float});
    expect(minimum(float, float)).toBe(float);
    expect(ENGINE.runKernel).toHaveBeenCalledWith(Minimum, {a: float, b: float});
    const left = new Tensor<Rank.R1>([2], 'float32', {}, 7);
    const right = new Tensor<Rank.R1>([3], 'float32', {}, 8);
    expect(() => maximum(left, right)).toThrowError();
    expect(() => minimum(left, right)).toThrowError();
  });
});
