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

import {backend_util, env, TensorInfo, util} from '@tensorflow/tfjs-core';

import {getWebGLContext} from './canvas_util';
import {getTextureConfig} from './tex_util';

export function callAndCheck<T>(gl: WebGLRenderingContext, func: () => T): T {
  const returnValue = func();
  if (env().getBool('DEBUG')) {
    checkWebGLError(gl);
  }
  return returnValue;
}

function checkWebGLError(gl: WebGLRenderingContext) {
  const error = gl.getError();
  if (error !== gl.NO_ERROR) {
    throw new Error('WebGL Error: ' + getWebGLErrorMessage(gl, error));
  }
}

// https://en.wikipedia.org/wiki/Half-precision_floating-point_format
const MIN_FLOAT16 = 5.96e-8;
const MAX_FLOAT16 = 65504;

export function canBeRepresented(num: number): boolean {
  if (env().getBool('WEBGL_RENDER_FLOAT32_ENABLED') || num === 0 ||
      (MIN_FLOAT16 < Math.abs(num) && Math.abs(num) < MAX_FLOAT16)) {
    return true;
  }
  return false;
}

export function getWebGLErrorMessage(
    gl: WebGLRenderingContext, status: number): string {
  switch (status) {
    case gl.NO_ERROR:
      return 'NO_ERROR';
    case gl.INVALID_ENUM:
      return 'INVALID_ENUM';
    case gl.INVALID_VALUE:
      return 'INVALID_VALUE';
    case gl.INVALID_OPERATION:
      return 'INVALID_OPERATION';
    case gl.INVALID_FRAMEBUFFER_OPERATION:
      return 'INVALID_FRAMEBUFFER_OPERATION';
    case gl.OUT_OF_MEMORY:
      return 'OUT_OF_MEMORY';
    case gl.CONTEXT_LOST_WEBGL:
      return 'CONTEXT_LOST_WEBGL';
    default:
      return `Unknown error code ${status}`;
  }
}

export function getExtensionOrThrow(
    gl: WebGLRenderingContext, extensionName: string): {} {
  return throwIfNull<{}>(
      // CG305: The DOM getExtension overload exposes a dynamically typed extension object or null.
      //@cg-expect-error
      gl, () => gl.getExtension(extensionName),
      'Extension "' + extensionName + '" not supported on this browser.');
}

export function createVertexShader(
    gl: WebGLRenderingContext, vertexShaderSource: string): WebGLShader {
  const vertexShader: WebGLShader = throwIfNull<WebGLShader>(
      gl, () => gl.createShader(gl.VERTEX_SHADER),
      'Unable to create vertex WebGLShader.');
  callAndCheck(gl, () => gl.shaderSource(vertexShader, vertexShaderSource));
  callAndCheck(gl, () => gl.compileShader(vertexShader));
  // CG305: The DOM shader parameter API returns a dynamically typed status; compare it with false.
  //@cg-expect-error
  if (gl.getShaderParameter(vertexShader, gl.COMPILE_STATUS) === false) {
    console.log(gl.getShaderInfoLog(vertexShader));
    throw new Error('Failed to compile vertex shader.');
  }
  return vertexShader;
}

export function createFragmentShader(
    gl: WebGLRenderingContext, fragmentShaderSource: string): WebGLShader {
  const fragmentShader: WebGLShader = throwIfNull<WebGLShader>(
      gl, () => gl.createShader(gl.FRAGMENT_SHADER),
      'Unable to create fragment WebGLShader.');
  callAndCheck(gl, () => gl.shaderSource(fragmentShader, fragmentShaderSource));
  callAndCheck(gl, () => gl.compileShader(fragmentShader));
  if (env().get('ENGINE_COMPILE_ONLY')) {
    return fragmentShader;
  }
  // CG305: The DOM shader parameter API returns a dynamically typed status; compare it with false.
  //@cg-expect-error
  if (gl.getShaderParameter(fragmentShader, gl.COMPILE_STATUS) === false) {
    logShaderSourceAndInfoLog(
        fragmentShaderSource, gl.getShaderInfoLog(fragmentShader));
    throw new Error('Failed to compile fragment shader.');
  }
  return fragmentShader;
}

const lineNumberRegex = /ERROR: [0-9]+:([0-9]+):/;
export function logShaderSourceAndInfoLog(
    shaderSource: string, shaderInfoLog: string) {
  const lineNumberRegexResult = lineNumberRegex.exec(shaderInfoLog);
  const lineNumber = lineNumberRegexResult == null ? 0 : Number(
      util.requiredProperty(lineNumberRegexResult, 1,
          () => new Error('Missing shader error line number.')));
  const shaderLines = shaderSource.split('\n');
  if (lineNumber < 1 || lineNumber > shaderLines.length) {
    console.log(`Couldn't parse line number in error: ${shaderInfoLog}`);
    console.log(shaderSource);
    return;
  }
  const pad = shaderLines.length.toString().length + 2;
  const linesWithLineNumbers = shaderLines.map(
      (line, lineNumber) =>
          util.rightPad((lineNumber + 1).toString(), pad) + line);
  let maxLineLength = 0;
  for (const line of linesWithLineNumbers) {
    maxLineLength = Math.max(line.length, maxLineLength);
  }

  const beforeErrorLines = linesWithLineNumbers.slice(0, lineNumber - 1);
  const errorLine = util.requiredProperty(linesWithLineNumbers, lineNumber - 1,
      () => new Error('Missing numbered shader source line.'));
  const afterErrorLines = linesWithLineNumbers.slice(lineNumber);

  console.log(beforeErrorLines.join('\n'));
  console.log(util.requiredProperty(shaderInfoLog.split('\n'), 0,
      () => new Error('Missing shader information log.')));
  console.log(
      `%c ${util.rightPad(errorLine, maxLineLength)}`,
      'border:1px solid red; background-color:#e3d2d2; color:#a61717');
  console.log(afterErrorLines.join('\n'));
}

export function createProgram(gl: WebGLRenderingContext): WebGLProgram {
  return throwIfNull<WebGLProgram>(
      gl, () => gl.createProgram(), 'Unable to create WebGLProgram.');
}

export function linkProgram(gl: WebGLRenderingContext, program: WebGLProgram) {
  callAndCheck(gl, () => gl.linkProgram(program));
  if (env().get('ENGINE_COMPILE_ONLY')) {
    return;
  }
  // CG305: The DOM program parameter API returns a dynamically typed link status.
  //@cg-expect-error
  if (gl.getProgramParameter(program, gl.LINK_STATUS) === false) {
    console.log(gl.getProgramInfoLog(program));
    throw new Error('Failed to link vertex and fragment shaders.');
  }
}

/// validateProgram is effectively "If we `useProgram(program); drawArrays();`,
/// give feedback in log about perf/correctness warnings or errors that would
/// occur."
/// So make sure we set up all vertex/texture/sampler/uniform data before
/// calling validateProgram!
export function validateProgram(
    gl: WebGLRenderingContext, program: WebGLProgram) {
  callAndCheck(gl, () => gl.validateProgram(program));
  // CG305: The DOM program parameter API returns a dynamically typed validation status.
  //@cg-expect-error
  if (gl.getProgramParameter(program, gl.VALIDATE_STATUS) === false) {
    console.log(gl.getProgramInfoLog(program));
    throw new Error('Shader program validation failed.');
  }
}

export function createStaticVertexBuffer(
    gl: WebGLRenderingContext, data: Float32Array): WebGLBuffer {
  const buffer: WebGLBuffer = throwIfNull<WebGLBuffer>(
      gl, () => gl.createBuffer(), 'Unable to create WebGLBuffer');
  callAndCheck(gl, () => gl.bindBuffer(gl.ARRAY_BUFFER, buffer));
  callAndCheck(gl, () => gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW));
  return buffer;
}

export function createStaticIndexBuffer(
    gl: WebGLRenderingContext, data: Uint16Array): WebGLBuffer {
  const buffer: WebGLBuffer = throwIfNull<WebGLBuffer>(
      gl, () => gl.createBuffer(), 'Unable to create WebGLBuffer');
  callAndCheck(gl, () => gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, buffer));
  callAndCheck(
      gl, () => gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, data, gl.STATIC_DRAW));
  return buffer;
}

export function getNumChannels(): number {
  if (env().getNumber('WEBGL_VERSION') === 2) {
    return 1;
  }
  return 4;
}

export function createTexture(gl: WebGLRenderingContext): WebGLTexture {
  return throwIfNull<WebGLTexture>(
      gl, () => gl.createTexture(), 'Unable to create WebGLTexture.');
}

export function validateTextureSize(width: number, height: number) {
  const maxTextureSize = env().getNumber('WEBGL_MAX_TEXTURE_SIZE');
  if ((width <= 0) || (height <= 0)) {
    const requested = `[${width}x${height}]`;
    throw new Error('Requested texture size ' + requested + ' is invalid.');
  }
  if ((width > maxTextureSize) || (height > maxTextureSize)) {
    const requested = `[${width}x${height}]`;
    const max = `[${maxTextureSize}x${maxTextureSize}]`;
    throw new Error(
        'Requested texture size ' + requested +
        ' greater than WebGL maximum on this browser / GPU ' + max + '.');
  }
}

export function createFramebuffer(gl: WebGLRenderingContext): WebGLFramebuffer {
  return throwIfNull<WebGLFramebuffer>(
      gl, () => gl.createFramebuffer(), 'Unable to create WebGLFramebuffer.');
}

export function bindVertexAttribute(
    gl: WebGLRenderingContext, program: WebGLProgram, attribute: string,
    buffer: WebGLBuffer, arrayEntriesPerItem: number, itemStrideInBytes: number,
    itemOffsetInBytes: number): boolean {
  const loc = gl.getAttribLocation(program, attribute);
  if (loc === -1) {
    // The GPU compiler decided to strip out this attribute because it's unused,
    // thus no need to bind.
    return false;
  }
  callAndCheck(gl, () => gl.bindBuffer(gl.ARRAY_BUFFER, buffer));
  callAndCheck(
      gl,
      () => gl.vertexAttribPointer(
          loc, arrayEntriesPerItem, gl.FLOAT, false, itemStrideInBytes,
          itemOffsetInBytes));
  callAndCheck(gl, () => gl.enableVertexAttribArray(loc));
  return true;
}

export function bindTextureUnit(
    gl: WebGLRenderingContext, texture: WebGLTexture, textureUnit: number) {
  validateTextureUnit(gl, textureUnit);
  callAndCheck(gl, () => gl.activeTexture(gl.TEXTURE0 + textureUnit));
  callAndCheck(gl, () => gl.bindTexture(gl.TEXTURE_2D, texture));
}

export function unbindTextureUnit(
    gl: WebGLRenderingContext, textureUnit: number) {
  validateTextureUnit(gl, textureUnit);
  callAndCheck(gl, () => gl.activeTexture(gl.TEXTURE0 + textureUnit));
  callAndCheck(gl, () => gl.bindTexture(gl.TEXTURE_2D, null));
}

export function getProgramUniformLocationOrThrow(
    gl: WebGLRenderingContext, program: WebGLProgram,
    uniformName: string): WebGLUniformLocation {
  return throwIfNull<WebGLUniformLocation>(
      gl, () => gl.getUniformLocation(program, uniformName),
      'uniform "' + uniformName + '" not present in program.');
}

export function getProgramUniformLocation(
    gl: WebGLRenderingContext, program: WebGLProgram,
    uniformName: string): WebGLUniformLocation {
  return gl.getUniformLocation(program, uniformName);
}

export function bindSamplerTexture(
    gl: WebGLRenderingContext, texture: WebGLTexture,
    uniformSamplerLocation: WebGLUniformLocation, textureUnit: number) {
  callAndCheck(gl, () => bindTextureUnit(gl, texture, textureUnit));
  callAndCheck(gl, () => gl.uniform1i(uniformSamplerLocation, textureUnit));
}

export function bindCanvasToFramebuffer(gl: WebGLRenderingContext) {
  callAndCheck(gl, () => gl.bindFramebuffer(gl.FRAMEBUFFER, null));
  callAndCheck(gl, () => gl.viewport(0, 0, gl.canvas.width, gl.canvas.height));
  callAndCheck(gl, () => gl.scissor(0, 0, gl.canvas.width, gl.canvas.height));
}

export function bindColorTextureToFramebuffer(
    gl: WebGLRenderingContext, texture: WebGLTexture,
    framebuffer: WebGLFramebuffer) {
  callAndCheck(gl, () => gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer));
  callAndCheck(
      gl,
      () => gl.framebufferTexture2D(
          gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0));
}

export function unbindColorTextureFromFramebuffer(
    gl: WebGLRenderingContext, framebuffer: WebGLFramebuffer) {
  callAndCheck(gl, () => gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer));
  callAndCheck(
      gl,
      () => gl.framebufferTexture2D(
          gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, null, 0));
}

export function validateFramebuffer(gl: WebGLRenderingContext) {
  const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
  if (status !== gl.FRAMEBUFFER_COMPLETE) {
    throw new Error(
        'Error binding framebuffer: ' + getFramebufferErrorMessage(gl, status));
  }
}

export function getFramebufferErrorMessage(
    gl: WebGLRenderingContext, status: number): string {
  switch (status) {
    case gl.FRAMEBUFFER_INCOMPLETE_ATTACHMENT:
      return 'FRAMEBUFFER_INCOMPLETE_ATTACHMENT';
    case gl.FRAMEBUFFER_INCOMPLETE_MISSING_ATTACHMENT:
      return 'FRAMEBUFFER_INCOMPLETE_MISSING_ATTACHMENT';
    case gl.FRAMEBUFFER_INCOMPLETE_DIMENSIONS:
      return 'FRAMEBUFFER_INCOMPLETE_DIMENSIONS';
    case gl.FRAMEBUFFER_UNSUPPORTED:
      return 'FRAMEBUFFER_UNSUPPORTED';
    default:
      return `unknown error ${status}`;
  }
}

function throwIfNull<T>(
    gl: WebGLRenderingContext, returnTOrNull: () => T | null,
    failureMessage: string): T {
  const tOrNull: T|null = callAndCheck(gl, () => returnTOrNull());
  if (tOrNull == null) {
    throw new Error(failureMessage);
  }
  return tOrNull;
}

function validateTextureUnit(gl: WebGLRenderingContext, textureUnit: number) {
  const maxTextureUnit = gl.MAX_COMBINED_TEXTURE_IMAGE_UNITS - 1;
  const glTextureUnit = textureUnit + gl.TEXTURE0;
  if (glTextureUnit < gl.TEXTURE0 || glTextureUnit > maxTextureUnit) {
    const textureUnitRange = `[gl.TEXTURE0, gl.TEXTURE${maxTextureUnit}]`;
    throw new Error(`textureUnit must be in ${textureUnitRange}.`);
  }
}

export function getBatchDim(shape: number[], dimsToSkip = 2): number {
  return util.sizeFromShape(shape.slice(0, shape.length - dimsToSkip));
}

export function getRowsCols(shape: number[]): [number, number] {
  if (shape.length === 0) {
    throw Error('Cannot get rows and columns of an empty shape array.');
  }

  return [
    shape.length > 1 ? backend_util.requiredDimension(shape, shape.length - 2) : 1,
    backend_util.requiredDimension(shape, shape.length - 1)
  ];
}

export function getShapeAs3D(shape: number[]): [number, number, number] {
  let shapeAs3D: [number, number, number] = [1, 1, 1];
  const isScalar = shape.length === 0 || (shape.length === 1 && backend_util.requiredDimension(shape, 0) === 1);
  if (!isScalar) {
    shapeAs3D =
        [getBatchDim(shape), ...getRowsCols(shape)] as [number, number, number];
  }
  return shapeAs3D;
}

/**
 * Find a squarish packed shape in texels, then convert to paired channels.
 * Packed rows and columns must remain even.
 */
function packedSquarishTextureShape(logShape: number[]): [number, number] {
  const batchDim = getBatchDim(logShape);
  const [rows, cols] = logShape.length ? getRowsCols(logShape) : [2, 2];
  const texels = batchDim * (rows / 2) * (cols / 2);
  return util.sizeToSquarishShape(texels).map(d => d * 2) as [number, number];
}

/** Preserve the first valid physical texture shape in the original priority. */
function preferredTextureShape(
    shape: number[], size: number, maxTexSize: number): [number, number]|null {
  if (shape.length <= 1 && size <= maxTexSize) {
    return [1, size];
  }
  if (shape.length === 2) {
    util.assertArrayLength(shape, 2);
    const [rows, cols] = shape;
    return rows <= maxTexSize && cols <= maxTexSize ? shape : null;
  }
  if (shape.length === 3) {
    util.assertArrayLength(shape, 3);
    const [d0, d1, d2] = shape;
    return firstFittingTextureShape(d0 * d1, d2, d0, d1 * d2, maxTexSize);
  }
  if (shape.length === 4) {
    util.assertArrayLength(shape, 4);
    const [d0, d1, d2, d3] = shape;
    return firstFittingTextureShape(
        d0 * d1 * d2, d3, d0, d1 * d2 * d3, maxTexSize);
  }
  return null;
}

/** Preserve the original flattening priority when both candidates fit. */
function firstFittingTextureShape(
    rows: number, cols: number, alternateRows: number, alternateCols: number,
    maxTexSize: number): [number, number]|null {
  if (rows <= maxTexSize && cols <= maxTexSize) {
    return [rows, cols];
  }
  if (alternateRows <= maxTexSize && alternateCols <= maxTexSize) {
    return [alternateRows, alternateCols];
  }
  return null;
}

export function getTextureShapeFromLogicalShape(
    logShape: number[], isPacked = false): [number, number] {
  let maxTexSize = env().getNumber('WEBGL_MAX_TEXTURE_SIZE');
  let maxSizeForNarrowTex =
      env().getNumber('WEBGL_MAX_SIZE_FOR_NARROW_TEXTURE');
  if (maxSizeForNarrowTex === Infinity &&
      env().getBool('WEBGL_AUTO_SQUARIFY_NARROW_TEXTURE_SHAPE')) {
    maxSizeForNarrowTex = maxTexSize / 2;
  }

  if (isPacked) {
    maxTexSize = maxTexSize * 2;
    maxSizeForNarrowTex = maxSizeForNarrowTex * 2;

    // This logic ensures we accurately count the number of packed texels needed
    // to accommodate the tensor. We can only pack values in the same texel if
    // they are from adjacent pairs of rows/cols within the same batch. So if a
    // tensor has 3 rows, we pretend it has 4 rows in order to account for the
    // fact that the texels containing the third row are half empty.
    logShape = logShape.map(
        (d, i) => i >= logShape.length - 2 ?
            util.nearestLargerEven(d) : d);

  }

  // Packed texture height is at least two channels per texel.
  if (isPacked && logShape.length === 1) {
    logShape = [2, backend_util.requiredDimension(logShape, 0)];
  }

  // If logical shape is 2, we don't squeeze, since we want to match physical.
  if (logShape.length !== 2) {
    const squeezeResult = util.squeezeShape(logShape);
    logShape = squeezeResult.newShape;
  }

  const size = util.sizeFromShape(logShape);
  let textureShape = preferredTextureShape(logShape, size, maxTexSize);

  // true if one edge length is 1 (1 or 2, if packed), while another edge
  // length exceeds maxSizeForNarrowTex.
  const isLongNarrowTex = textureShape != null &&
      Math.max(...textureShape) > maxSizeForNarrowTex &&
      Math.min(...textureShape) <= (isPacked ? 2 : 1) &&
      Math.min(...textureShape) > 0;

  if (textureShape == null || isLongNarrowTex) {
    textureShape = isPacked ?
        packedSquarishTextureShape(logShape) :
        util.sizeToSquarishShape(size);
  }

  return textureShape;
}

function isEven(n: number): boolean {
  return n % 2 === 0;
}

/**
 * This determines whether reshaping a packed texture requires rearranging
 * the data within the texture, assuming 2x2 packing.
 */
export function isReshapeFree(shape1: number[], shape2: number[]): boolean {
  shape1 = shape1.slice(-2);
  shape2 = shape2.slice(-2);

  if (util.arraysEqual(shape1, shape2)) {
    return true;
  }

  if (!shape1.length || !shape2.length) {  // One of the shapes is a scalar.
    return true;
  }

  if (shape1.includes(0) || shape2.includes(0)) {
    return true;
  }

  // A vector-to-matrix reshape is free when the last dimensions agree,
  // or the packed dimensions both have an even width.
  const shape1Cols = backend_util.requiredDimension(shape1, shape1.length - 1);
  const shape2Cols = backend_util.requiredDimension(shape2, shape2.length - 1);
  const first1 = backend_util.requiredDimension(shape1, 0);
  const first2 = backend_util.requiredDimension(shape2, 0);
  if (shape1.length !== shape2.length &&
      (shape1Cols === shape2Cols ||
       (isEven(shape1Cols) && isEven(shape2Cols) &&
        (first1 === 1 || first2 === 1)))) {
    return true;
  }
  const sameSecondDimension = shape1.length === shape2.length &&
      (shape1.length === 1 || shape1Cols === shape2Cols);
  return sameSecondDimension && isEven(first1) && isEven(first2);
}

/** Validate numeric values returned by the loosely typed WebGL API. */
// CG305: WebGL parameter results are dynamically typed until validated as numbers.
//@cg-expect-error
export function requireGLNumber(value: unknown, name: string): number {
  if (typeof value !== 'number') {
    throw new Error(`Expected numeric WebGL parameter ${name}.`);
  }
  return value;
}

/** Validate a boolean result without coercing malformed driver responses. */
// CG305: WebGL parameter results are dynamically typed until validated as booleans.
//@cg-expect-error
export function requireGLBoolean(value: unknown, name: string): boolean {
  if (typeof value !== 'boolean') {
    throw new Error(`Expected boolean WebGL parameter ${name}.`);
  }
  return value;
}

export function getBooleanParameter(
    gl: Pick<WebGLRenderingContext, 'getParameter'>, name: number): boolean {
  // CG305: The DOM parameter result is checked as boolean before use.
  //@cg-expect-error
  return requireGLBoolean(gl.getParameter(name), String(name));
}

export function getNumericQueryParameter(
    gl: Pick<WebGL2RenderingContext, 'getQueryParameter'>, query: WebGLQuery,
    name: number): number {
  // CG305: The DOM query parameter result is checked as number before use.
  //@cg-expect-error
  return requireGLNumber(gl.getQueryParameter(query, name), String(name));
}

export function getBooleanQueryParameter(
    gl: Pick<WebGL2RenderingContext, 'getQueryParameter'>, query: WebGLQuery,
    name: number): boolean {
  // CG305: The DOM query parameter result is checked as boolean before use.
  //@cg-expect-error
  return requireGLBoolean(gl.getQueryParameter(query, name), String(name));
}

export function getNumericParameter(
    gl: Pick<WebGLRenderingContext, 'getParameter'>, name: number): number {
  // CG305: The DOM parameter result is checked as number before use.
  //@cg-expect-error
  return requireGLNumber(gl.getParameter(name), String(name));
}

export function getNumericTextureParameter(
    gl: Pick<WebGLRenderingContext, 'getTexParameter'>, target: number,
    name: number): number {
  // CG305: The DOM texture parameter result is checked as number before use.
  //@cg-expect-error
  return requireGLNumber(gl.getTexParameter(target, name), String(name));
}

export function getInt32Parameter(
    gl: Pick<WebGLRenderingContext, 'getParameter'>, name: number):
    Int32Array {
  // CG305: The dynamic DOM parameter result is validated before returning a typed value.
  //@cg-expect-error
  const value: unknown = gl.getParameter(name);
  if (!(value instanceof Int32Array)) {
    throw new Error(`Expected Int32Array WebGL parameter ${name}.`);
  }
  return value;
}

// We cache webgl params because the environment gets reset between
// unit tests and we don't want to constantly query the WebGLContext for
// MAX_TEXTURE_SIZE.
let MAX_TEXTURE_SIZE: number;
let MAX_TEXTURES_IN_SHADER: number;

export function getWebGLMaxTextureSize(webGLVersion: number): number {
  if (MAX_TEXTURE_SIZE == null) {
    const gl = getWebGLContext(webGLVersion);
    MAX_TEXTURE_SIZE = getNumericParameter(gl, gl.MAX_TEXTURE_SIZE);
  }
  return MAX_TEXTURE_SIZE;
}

export function resetMaxTextureSize() {
  MAX_TEXTURE_SIZE = null;
}
export function resetMaxTexturesInShader() {
  MAX_TEXTURES_IN_SHADER = null;
}

export function getMaxTexturesInShader(webGLVersion: number): number {
  if (MAX_TEXTURES_IN_SHADER == null) {
    const gl = getWebGLContext(webGLVersion);
    MAX_TEXTURES_IN_SHADER = getNumericParameter(gl, gl.MAX_TEXTURE_IMAGE_UNITS);
  }
  // We cap at 16 to avoid spurious runtime "memory exhausted" error.
  return Math.min(16, MAX_TEXTURES_IN_SHADER);
}

export function getWebGLDisjointQueryTimerVersion(webGLVersion: number):
    number {
  if (webGLVersion === 0) {
    return 0;
  }

  const gl = getWebGLContext(webGLVersion);
  if (hasExtension(gl, 'EXT_disjoint_timer_query_webgl2') &&
      webGLVersion === 2) {
    return 2;
  }
  if (hasExtension(gl, 'EXT_disjoint_timer_query')) {
    return 1;
  }
  return 0;
}

export function hasExtension(gl: WebGLRenderingContext, extensionName: string) {
  // CG305: The DOM extension lookup may return different extension types or null.
  //@cg-expect-error
  const ext = gl.getExtension(extensionName);
  return ext != null;
}

export const COLOR_BUFFER_FLOAT = 'EXT_color_buffer_float';
export const COLOR_BUFFER_HALF_FLOAT = 'EXT_color_buffer_half_float';
type ColorBufferExtension = typeof COLOR_BUFFER_FLOAT|typeof COLOR_BUFFER_HALF_FLOAT;

/** WebGL 2 prefers full float rendering before checking the half-float fallback. */
export function selectColorBufferExtension(
    supports: (name: ColorBufferExtension) => boolean): ColorBufferExtension|null {
  if (supports(COLOR_BUFFER_FLOAT)) {
    return COLOR_BUFFER_FLOAT;
  }
  return supports(COLOR_BUFFER_HALF_FLOAT) ? COLOR_BUFFER_HALF_FLOAT : null;
}

export function isWebGLVersionEnabled(webGLVersion: 1|2) {
  try {
    const gl = getWebGLContext(webGLVersion);
    if (gl != null) {
      return true;
    }
  } catch (e) {
    // CG305: WebGL context creation may throw arbitrary JavaScript values.
    //@cg-expect-error
    console.log('Error when getting WebGL context: ', e);
    return false;
  }
  return false;
}

export function canRenderFloat(webGLVersion: number):
    boolean {
  if (webGLVersion === 0) {
    return false;
  }

  const gl = getWebGLContext(webGLVersion);

  const floatExtension = webGLVersion === 1 ?
      'OES_texture_float' : COLOR_BUFFER_FLOAT;
  if (!hasExtension(gl, floatExtension)) {
    return false;
  }

  const isFrameBufferComplete = probeFloatFramebuffer(gl);
  return isFrameBufferComplete;
}

/**
 * Check if we can download values from a float/half-float texture.
 *
 * Note that for performance reasons we use binding a texture to a framebuffer
 * as a proxy for ability to download float values later using readPixels. The
 * texture params of this texture will not match those in readPixels exactly
 * but if we are unable to bind some kind of float texture to the frameBuffer
 * then we definitely will not be able to read float values from it.
 */
/** Inspect the two possible colour-buffer extensions on WebGL 2. */
function downloadFloatTextureWebGL2(gl: WebGLRenderingContext): boolean {
  const extension = selectColorBufferExtension(name => hasExtension(gl, name));
  if (extension === COLOR_BUFFER_FLOAT) {
    return probeFloatFramebuffer(gl);
  }
  if (extension === COLOR_BUFFER_HALF_FLOAT) {
    const textureHalfFloatExtension = gl.getExtension(COLOR_BUFFER_HALF_FLOAT);
    return probeHalfFloatFramebuffer(
        gl, textureHalfFloatExtension);
  }
  return false;
}

export function isDownloadFloatTextureEnabled(webGLVersion: number): boolean {
  if (webGLVersion === 0) {
    return false;
  }
  const gl = getWebGLContext(webGLVersion);
  if (webGLVersion !== 1) {
    return downloadFloatTextureWebGL2(gl);
  }
  if (!hasExtension(gl, 'OES_texture_float') ||
      !hasExtension(gl, 'WEBGL_color_buffer_float')) {
    return false;
  }
  return probeFloatFramebuffer(gl);
}

function probeFloatFramebuffer(gl: WebGLRenderingContext):
    boolean {
  const texConfig = getTextureConfig(gl);

  const texture = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, texture);

  const width = 1;
  const height = 1;
  gl.texImage2D(
      gl.TEXTURE_2D, 0, texConfig.internalFormatFloat, width, height, 0,
      texConfig.textureFormatFloat, texConfig.textureTypeFloat, null);

  const frameBuffer = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, frameBuffer);
  gl.framebufferTexture2D(
      gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);

  const isFrameBufferComplete =
      gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;

  gl.bindTexture(gl.TEXTURE_2D, null);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.deleteTexture(texture);
  gl.deleteFramebuffer(frameBuffer);

  return isFrameBufferComplete;
}

function probeHalfFloatFramebuffer(
    gl: WebGLRenderingContext, textureHalfFloatExtension: {}): boolean {
  const texConfig = getTextureConfig(gl, textureHalfFloatExtension);
  const texture = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, texture);

  const width = 1;
  const height = 1;
  gl.texImage2D(
      gl.TEXTURE_2D, 0, texConfig.internalFormatHalfFloat, width, height, 0,
      texConfig.textureFormatFloat, texConfig.textureTypeHalfFloat, null);

  const frameBuffer = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, frameBuffer);
  gl.framebufferTexture2D(
      gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);

  const isFrameBufferComplete =
      gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;

  gl.bindTexture(gl.TEXTURE_2D, null);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.deleteTexture(texture);
  gl.deleteFramebuffer(frameBuffer);

  return isFrameBufferComplete;
}

export function isWebGLFenceEnabled(webGLVersion: number) {
  if (webGLVersion !== 2) {
    return false;
  }
  const gl = getWebGLContext(webGLVersion);

  // CG305: Fence synchronization capability is optional and checked before use.
  //@cg-expect-error
  const isEnabled = 'fenceSync' in gl && gl.fenceSync != null;
  return isEnabled;
}

export function assertNotComplex(
    tensor: TensorInfo|TensorInfo[], opName: string): void {
  if (!Array.isArray(tensor)) {
    tensor = [tensor];
  }
  tensor.forEach(t => {
    if (t != null) {
      util.assert(
          t.dtype !== 'complex64',
          () => `${opName} does not support complex64 tensors ` +
              'in the WebGL backend.');
    }
  });
}

// Compatibility exports for consumers of the public WebGL utility namespace.
export {
  bindVertexAttribute as bindVertexBufferToProgramAttribute,
  bindSamplerTexture as bindTextureToProgramUniformSampler,
  canRenderFloat as isCapableOfRenderingToFloatTexture
};
