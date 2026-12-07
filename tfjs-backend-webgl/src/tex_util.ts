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

import {backend_util, DataId, DataType, env, TensorInfo, util} from '@tensorflow/tfjs-core';

export enum PackingScheme {
  /**
   * All values in a single texel are densely packed without any constraints.
   *
   * This is how the shader encodes a tensor with shape = [2, 3, 4]
   * (indices are [batch, row, col]).
   *
   * 000|001   010|011   020|021
   * -------   -------   -------
   * 002|003   012|013   022|023
   *
   * 100|101   110|111   120|121
   * -------   -------   -------
   * 102|103   112|113   122|123
   *
   */
  DENSE,

  /**
   * Single texels contain only values from the same batch, and from adjacent
   * rows and columns.
   *
   * This is how the shader encodes a tensor with shape = [2, 3, 5]
   * (indices are [batch, row, col]).
   *
   * 000|001   002|003   004|xxx   020|021   022|023   024|xxx
   * -------   -------   -------   -------   -------   -------
   * 010|011   012|013   014|xxx   xxx|xxx   xxx|xxx   xxx|xxx
   *
   * 100|101   102|103   104|xxx   120|121   122|123   124|xxx
   * -------   -------   -------   -------   -------   -------
   * 110|111   112|113   114|xxx   xxx|xxx   xxx|xxx   xxx|xxx
   *
   */
  SHARED_BATCH
}

export enum TextureUsage {
  RENDER,
  UPLOAD,
  PIXELS,
  DOWNLOAD
}

export enum PhysicalTextureType {
  UNPACKED_FLOAT16,
  UNPACKED_FLOAT32,
  PACKED_4X1_UNSIGNED_BYTE,
  PACKED_2X2_FLOAT32,
  PACKED_2X2_FLOAT16
}

export interface Texture {
  texture: WebGLTexture;
  texShape: [number, number];
}
export interface TextureData {
  // Required.
  shape: number[];
  dtype: DataType;

  // Optional.
  // CG305: CPU-resident data can be absent when the texture owns the tensor storage.
  //@cg-expect-error
  values?: backend_util.BackendValues;
  // CG305: A texture is absent before allocation or for a complex parent tensor.
  //@cg-expect-error
  texture?: Texture;
  // For complex numbers, the real and imaginary parts are stored as their own
  // individual tensorInfos, with a parent joining the two with the
  // complexTensors field. When this is defined, texture will be null.
  // CG305: Only complex parent tensors have component tensor metadata.
  //@cg-expect-error
  complexTensorInfos?: {real: TensorInfo, imag: TensorInfo};
  /** [rows, columns] shape of the texture. */
  // CG305: Texture shape is absent until texture allocation.
  //@cg-expect-error
  texShape?: [number, number];
  // CG305: Usage metadata may be absent before GPU allocation.
  //@cg-expect-error
  usage?: TextureUsage;
  // CG305: Packing metadata may be absent and is interpreted as unpacked.
  //@cg-expect-error
  isPacked?: boolean;

  refCount: number;

  // Available when the tensor has been sliced.
  // CG305: Only sliced tensors carry slice metadata.
  //@cg-expect-error
  slice?: {
    // Offset in the 'flat index' space.
    flatOffset: number;
    // Used for counting how many sliced tensors point to the same texture.
    origDataId: DataId;
  };
}

/** Omitted packing metadata has the same read/dispatch semantics as false. */
export function textureIsPacked(data: TextureData): boolean {
  // CG305: Omitted packing metadata intentionally has the same meaning as false.
  //@cg-expect-error
  return !!data.isPacked;
}

/** Read CPU-resident storage without copying, decoding or manufacturing values. */
export function requireTextureValues(data: TextureData): backend_util.BackendValues {
  return util.requiredProperty(data, 'values',
      () => new Error('CPU tensor values are not available.'));
}

/** Require the texture allocated for a GPU operation. */
export function requireTexture(data: TextureData): Texture {
  const texture = util.requiredProperty(data, 'texture',
      () => new Error('GPU texture is not allocated.'));
  return texture;
}

/** Require the physical dimensions of a GPU texture. */
export function requireTextureShape(data: TextureData): [number, number] {
  const shape = util.requiredProperty(data, 'texShape',
      () => new Error('GPU texture shape is not available.'));
  return shape;
}

export function unpackedTextureShape(
    rows: number, columns: number): [number, number] {
  return [columns, rows];
}

export function unpackedArraySize(
    matrixSize: number, channelsPerTexture: number): number {
  return matrixSize * channelsPerTexture;
}

export function colorTextureShape(
    rows: number, columns: number): [number, number] {
  return [columns * 4, rows];
}

/**
 * Get shape for densely packed RGBA texture.
 */
export function getDenseTexShape(shape: number[]): [number, number] {
  const size = util.sizeFromShape(shape);
  const texelsNeeded = Math.ceil(size / 4);
  return util.sizeToSquarishShape(texelsNeeded);
}

export function unpackedMatrixSize(
    unpackedSize: number, channelsPerTexture: number): number {
  if (unpackedSize % channelsPerTexture !== 0) {
    throw new Error(
        `unpackedSize (${unpackedSize}) must be a multiple of ` +
        `${channelsPerTexture}`);
  }
  return unpackedSize / channelsPerTexture;
}

export function decodeRgbaMatrix(
    unpackedArray: Float32Array, matrix: Float32Array, channels: number) {
  const requiredSize = unpackedArray.length * channels / 4;
  if (matrix.length < requiredSize) {
    throw new Error(
        `matrix length (${matrix.length}) must be >= ${requiredSize}`);
  }
  let dst = 0;
  for (let src = 0; src < unpackedArray.length; src += 4) {
    for (let c = 0; c < channels; c++) {
      // CG305: The loop copies selected channels from RGBA pixels; retain the existing typed-array indexing semantics.
      //@cg-expect-error
      matrix[dst++] = unpackedArray[src + c];
    }
  }
}

export function packedTextureShape(
    rows: number, columns: number): [number, number] {
  return [
    Math.max(1, Math.ceil(columns / 2)), Math.max(1, Math.ceil(rows / 2))
  ];
}

export function packedRgbaSize(
    rows: number, columns: number): number {
  const [w, h] = packedTextureShape(rows, columns);
  return w * h * 4;
}

export interface TextureConfig {
  internalFormatFloat: number;
  textureFormatFloat: number;
  internalFormatPackedHalfFloat: number;
  internalFormatHalfFloat: number;
  internalFormatPackedFloat: number;

  // The format to use during a gl.readPixels call.
  downloadTextureFormat: number;
  // How many channels need to be unpacked after a gl.readPixels call.
  downloadUnpackNumChannels: number;

  defaultNumChannels: number;
  textureTypeHalfFloat: number;
  textureTypeFloat: number;
}

/** Numeric texture constants required from a WebGL 2 context. */
export interface WebGL2TextureEnums {
  R32F: number;
  R16F: number;
  RGBA16F: number;
  RGBA32F: number;
  RED: number;
  HALF_FLOAT: number;
  RGBA8: number;
}

function hasWebGL2TextureEnums(gl: object): gl is WebGL2TextureEnums {
  // CG305: WebGL2 capability checking validates arbitrary extension properties before use.
  //@cg-expect-error
  return 'R32F' in gl && typeof gl.R32F === 'number' &&
      // CG305: The runtime enum is checked for numeric type before use.
      //@cg-expect-error
      'R16F' in gl && typeof gl.R16F === 'number' &&
      // CG305: The runtime enum is checked for numeric type before use.
      //@cg-expect-error
      'RGBA16F' in gl && typeof gl.RGBA16F === 'number' &&
      // CG305: The runtime enum is checked for numeric type before use.
      //@cg-expect-error
      'RGBA32F' in gl && typeof gl.RGBA32F === 'number' &&
      // CG305: The runtime enum is checked for numeric type before use.
      //@cg-expect-error
      'RED' in gl && typeof gl.RED === 'number' &&
      // CG305: The runtime enum is checked for numeric type before use.
      //@cg-expect-error
      'HALF_FLOAT' in gl && typeof gl.HALF_FLOAT === 'number' &&
      // CG305: The runtime enum is checked for numeric type before use.
      //@cg-expect-error
      'RGBA8' in gl && typeof gl.RGBA8 === 'number';
}

export function requireWebGL2TextureEnums(gl: object): WebGL2TextureEnums {
  if (!hasWebGL2TextureEnums(gl)) {
    throw new Error('Missing WebGL 2 texture constants.');
  }
  return gl;
}

function halfFloatExtensionType(extension: {}): number {
  if (extension == null) {
    return null;
  }
  if (typeof extension === 'object' && 'HALF_FLOAT_OES' in extension &&
      // CG305: The extension property is validated at runtime before its numeric constant is returned.
      //@cg-expect-error
      typeof extension.HALF_FLOAT_OES === 'number') {
    return extension.HALF_FLOAT_OES;
  }
  throw new Error('Missing HALF_FLOAT_OES texture constant.');
}

export function getTextureConfig(
    // CG305: WebGL1 callers may omit the half-float extension.
    //@cg-expect-error
    gl: WebGLRenderingContext, textureHalfFloatExtension?: {}): TextureConfig {

  let internalFormatFloat: number;
  let internalFormatHalfFloat: number;
  let internalFormatPackedHalfFloat: number;
  let internalFormatPackedFloat: number;
  let textureFormatFloat: number;

  let downloadTextureFormat: number;
  let downloadUnpackNumChannels: number;

  let defaultNumChannels: number;
  let textureTypeHalfFloat: number;
  let textureTypeFloat: number;

  if (env().getNumber('WEBGL_VERSION') === 2) {
    const gl2 = requireWebGL2TextureEnums(gl);
    internalFormatFloat = gl2.R32F;
    internalFormatHalfFloat = gl2.R16F;
    internalFormatPackedHalfFloat = gl2.RGBA16F;
    internalFormatPackedFloat = gl2.RGBA32F;
    textureFormatFloat = gl2.RED;
    downloadUnpackNumChannels = 4;
    defaultNumChannels = 1;
    textureTypeHalfFloat = gl2.HALF_FLOAT;
    textureTypeFloat = gl.FLOAT;
    downloadTextureFormat = gl2.RGBA8;
  } else {
    internalFormatFloat = gl.RGBA;
    internalFormatHalfFloat = gl.RGBA;
    internalFormatPackedHalfFloat = gl.RGBA;
    internalFormatPackedFloat = gl.RGBA;
    textureFormatFloat = gl.RGBA;
    downloadUnpackNumChannels = 4;
    defaultNumChannels = 4;
    textureTypeHalfFloat = halfFloatExtensionType(textureHalfFloatExtension);
    textureTypeFloat = gl.FLOAT;
    downloadTextureFormat = gl.RGBA;
  }

  return {
    internalFormatFloat,
    internalFormatHalfFloat,
    internalFormatPackedHalfFloat,
    internalFormatPackedFloat,
    textureFormatFloat,
    downloadTextureFormat,
    downloadUnpackNumChannels,
    defaultNumChannels,
    textureTypeHalfFloat,
    textureTypeFloat
  };
}
