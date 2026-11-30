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

import {DataType, TypedArray} from './types';
import {computeStrides, isString, requiredNumericEntry, rightPad, sizeFromShape} from './util';

// Maximum number of values before we decide to show ellipsis.
const FORMAT_LIMIT_NUM_VALS = 20;
// Number of first and last values to show when displaying a, b,...,y, z.
const FORMAT_NUM_FIRST_LAST_VALS = 3;
// Number of significant digits to show.
const FORMAT_NUM_SIG_DIGITS = 7;

export function tensorToString(
    vals: TypedArray|string[], shape: number[], dtype: DataType,
    verbose: boolean) {
  const strides = computeStrides(shape);
  const padPerCol = computeMaxSizePerColumn(vals, shape, dtype, strides);
  const rank = shape.length;
  const valsLines = subTensorToString(vals, shape, dtype, strides, padPerCol);
  const lines = ['Tensor'];
  if (verbose) {
    lines.push(`  dtype: ${dtype}`);
    lines.push(`  rank: ${rank}`);
    lines.push(`  shape: [${shape}]`);
    lines.push(`  values:`);
  }
  lines.push(valsLines.map(l => '    ' + l).join('\n'));
  return lines.join('\n');
}

function requiredFormatEntry<T>(values: ArrayLike<T>, index: number): NonNullable<T> {
  const value = values[index] ?? null;
  if (value == null) {
    throw new Error(`Missing tensor format entry at index ${index}.`);
  }
  return value;
}

function computeMaxSizePerColumn(
    vals: TypedArray|string[], shape: number[], dtype: DataType,
    strides: number[]): number[] {
  if (shape.length < 2) {
    return [];
  }
  const n = sizeFromShape(shape);
  const numCols = requiredNumericEntry(strides, strides.length - 1);
  const padPerCol = new Array<number>(numCols).fill(0);
  const valuesOrTuples: ArrayLike<number|string|[number, number]> =
      dtype === 'complex64' ? createComplexTuples(vals) : vals;

  for (let row = 0; row < n / numCols; row++) {
    const offset = row * numCols;
    for (let j = 0; j < numCols; j++) {
      padPerCol[j] = Math.max(
          requiredNumericEntry(padPerCol, j),
          valToString(requiredFormatEntry(valuesOrTuples, offset + j), 0, dtype).length);
    }
  }
  return padPerCol;
}

function valToString(
    val: number|string|[number, number], pad: number, dtype: DataType) {
  if (Array.isArray(val)) {
    return rightPad(
        `${parseFloat(val[0].toFixed(FORMAT_NUM_SIG_DIGITS))} + ` +
        `${parseFloat(val[1].toFixed(FORMAT_NUM_SIG_DIGITS))}j`, pad);
  }
  if (isString(val)) {
    return rightPad(`'${val}'`, pad);
  }
  if (dtype === 'bool') {
    return rightPad(boolNumToString(val), pad);
  }
  return rightPad(
      parseFloat(val.toFixed(FORMAT_NUM_SIG_DIGITS)).toString(), pad);
}

function boolNumToString(v: number|string): string {
  return v === 0 ? 'false' : 'true';
}

/** Format a scalar without passing a nested conditional through recursion. */
function scalarTensorToString(
    vals: TypedArray|string[], dtype: DataType): string[] {
  if (dtype === 'complex64') {
    const complexTuple = createComplexTuples(vals);
    return [valToString(requiredFormatEntry(complexTuple, 0), 0, dtype)];
  }
  const value = requiredFormatEntry<number|string>(vals, 0);
  if (dtype === 'bool') {
    return [boolNumToString(value)];
  }
  return [value.toString()];
}

/** Format one tensor row, including its abbreviated long-array form. */
function vectorTensorToString(
    vals: TypedArray|string[], size: number, dtype: DataType,
    storagePerElement: number, padPerCol: number[]): string[] {
  if (size <= FORMAT_LIMIT_NUM_VALS) {
    const displayVals = formatVectorValues(vals, dtype);
    return ['[' + displayVals.map(
        (x, i) => valToString(x, padPerCol[i] ?? 0, dtype)).join(', ') + ']'];
  }
  const firstValsSize = FORMAT_NUM_FIRST_LAST_VALS * storagePerElement;
  const firstVals = formatVectorValues(vals.slice(0, firstValsSize), dtype);
  const lastVals = formatVectorValues(vals.slice(
      (size - FORMAT_NUM_FIRST_LAST_VALS) * storagePerElement,
      size * storagePerElement), dtype);
  return [
    '[' +
    firstVals.map((x, i) => valToString(x, padPerCol[i] ?? 0, dtype)).join(', ') +
    ', ..., ' +
    lastVals.map((x, i) => valToString(
        x, padPerCol[size - FORMAT_NUM_FIRST_LAST_VALS + i] ?? 0, dtype)).join(', ') +
    ']'
  ];
}

function formatVectorValues(vals: TypedArray|string[], dtype: DataType):
    Array<number|string|[number, number]> {
  return dtype === 'complex64' ? createComplexTuples(vals) :
                                Array.from<number|string>(vals);
}

function subTensorToString(
    vals: TypedArray|string[], shape: number[], dtype: DataType,
    strides: number[], padPerCol: number[], isLast = true): string[] {
  const storagePerElement = dtype === 'complex64' ? 2 : 1;

  const rank = shape.length;
  if (rank === 0) {
    return scalarTensorToString(vals, dtype);
  }
  const size = requiredNumericEntry(shape, 0);
  if (rank === 1) {
    return vectorTensorToString(
        vals, size, dtype, storagePerElement, padPerCol);
  }

  // The array is rank 2 or more.
  const subshape = shape.slice(1);
  const substrides = strides.slice(1);
  const stride = requiredNumericEntry(strides, 0) * storagePerElement;
  const lines: string[] = [];
  if (size > FORMAT_LIMIT_NUM_VALS) {
    for (let i = 0; i < FORMAT_NUM_FIRST_LAST_VALS; i++) {
      const start = i * stride;
      const end = start + stride;
      lines.push(...subTensorToString(
          vals.slice(start, end), subshape, dtype, substrides, padPerCol,
          false /* isLast */));
    }
    lines.push('...');
    for (let i = size - FORMAT_NUM_FIRST_LAST_VALS; i < size; i++) {
      const start = i * stride;
      const end = start + stride;
      lines.push(...subTensorToString(
          vals.slice(start, end), subshape, dtype, substrides, padPerCol,
          i === size - 1 /* isLast */));
    }
  } else {
    for (let i = 0; i < size; i++) {
      const start = i * stride;
      const end = start + stride;
      lines.push(...subTensorToString(
          vals.slice(start, end), subshape, dtype, substrides, padPerCol,
          i === size - 1 /* isLast */));
    }
  }
  const sep = rank === 2 ? ',' : '';
  lines[0] = '[' + (size > 0 ? requiredFormatEntry(lines, 0) + sep : '');
  for (let i = 1; i < lines.length - 1; i++) {
    lines[i] = ' ' + requiredFormatEntry(lines, i) + sep;
  }
  let newLineSep = ',\n';
  for (let i = 2; i < rank; i++) {
    newLineSep += '\n';
  }
  lines[lines.length - 1] =
      ' ' + requiredFormatEntry(lines, lines.length - 1) + ']' + (isLast ? '' : newLineSep);
  return lines;
}

function createComplexTuples(vals: ArrayLike<number|string>): Array<[number, number]> {
  const complexTuples: Array<[number, number]> = [];
  for (let i = 0; i < vals.length; i += 2) {
    const real = requiredFormatEntry(vals, i);
    const imag = requiredFormatEntry(vals, i + 1);
    if (typeof real !== 'number' || typeof imag !== 'number') {
      throw new Error('Complex tensor components must be numeric.');
    }
    complexTuples.push([real, imag]);
  }
  return complexTuples;
}
