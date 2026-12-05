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

import {backend_util, env, Tensor, TypedArray, util} from '@tensorflow/tfjs-core';

import {GPGPUContext, GPGPUContextProgram} from './gpgpu_context';
import {shaderEntry} from './packing_util';
import * as shader_compiler from './shader_compiler';
import {InputInfo, ShapeInfo, UniformType} from './shader_compiler';
import {PackingScheme, requireTexture, requireTextureShape, TextureData, TextureUsage, textureIsPacked} from './tex_util';
import {createFragmentShader} from './webgl_util';

export interface GPGPUProgram {
  variableNames: string[];
  outputShape: number[];
  userCode: string;
  // CG305: Shape uniforms are optional for programs with fixed shapes.
  //@cg-expect-error
  enableShapeUniforms?: boolean;
  /** If true, this program expects packed input textures. Defaults to false. */
  // CG305: Input packing is optional.
  //@cg-expect-error
  packedInputs?: boolean;
  /** If true, this program produces a packed texture. Defaults to false. */
  // CG305: Output packing is optional.
  //@cg-expect-error
  packedOutput?: boolean;
  /**
   * Affects what type of texture we allocate for the output. Defaults to
   * `TextureUsage.RENDER`.
   */
  // CG305: Programs can omit explicit output texture usage.
  //@cg-expect-error
  outTexUsage?: TextureUsage;
  /**
   * The type of scheme to use when packing texels for the output values.
   * See `PackingScheme` for details. Defaults to `PackingScheme.SHARED_BATCH`.
   */
  // CG305: Programs can omit an output packing scheme.
  //@cg-expect-error
  outPackingScheme?: PackingScheme;
  // CG305: Programs can omit custom uniforms.
  //@cg-expect-error
  customUniforms?:
      // CG305: Scalar uniforms do not require an array index.
      //@cg-expect-error
      Array<{name: string; arrayIndex?: number; type: UniformType;}>;
}

export interface GPGPUBinary extends GPGPUBinaryLocations {
  webGLProgram: GPGPUContextProgram;
  program: GPGPUProgram;
  source: string;
  fragmentShader: WebGLShader;
  inShapeInfos: ShapeInfo[];
  outShapeInfo: ShapeInfo;
}

export interface GPGPUBinaryLocations {
  // CG305: Programs without custom uniforms need no custom uniform locations.
  //@cg-expect-error
  customUniformLocations?: WebGLUniformLocation[];
  infLoc: WebGLUniformLocation;
  nanLoc: WebGLUniformLocation;
  // CG305: Programs without output shape uniforms have no shape location.
  //@cg-expect-error
  outShapeLocation?: WebGLUniformLocation;
  // CG305: Programs without output stride uniforms have no stride location.
  //@cg-expect-error
  outShapeStridesLocation?: WebGLUniformLocation;
  // CG305: Programs without texture-shape uniforms have no texture shape location.
  //@cg-expect-error
  outTexShapeLocation?: WebGLUniformLocation;
  // CG305: A binary may omit cached variable locations.
  //@cg-expect-error
  variablesLocations?: GPGPUVariableLocations[];
}

export interface GPGPUVariableLocations {
  name: string;
  uniform: WebGLUniformLocation;
  offset: WebGLUniformLocation;
  // CG305: A variable need not have a shape uniform location.
  //@cg-expect-error
  shape?: WebGLUniformLocation;
  // CG305: A variable need not have a texture shape uniform location.
  //@cg-expect-error
  texShape?: WebGLUniformLocation;
}

export interface TensorData {
  shape: number[];
  texData: TextureData;
  isUniform: boolean;
  // Available when we decide to upload as uniform instead of texture.
  // CG305: Texture-backed inputs do not require uniform CPU values.
  //@cg-expect-error
  uniformValues?: TypedArray;
}

export function compileProgram<T extends Tensor, K extends Tensor>(
    gpgpu: GPGPUContext, program: GPGPUProgram, inputs: TensorData[],
    output: TensorData): GPGPUBinary {
  const inputInfos: InputInfo[] = inputs.map((input, i) => {
    const shapeInfo: ShapeInfo = {
      logicalShape: input.shape,
      texShape: input.isUniform ? null : requireTextureShape(input.texData),
      isUniform: input.isUniform,
      isPacked: input.isUniform ? false : textureIsPacked(input.texData),
      flatOffset: null
    };
    // CG305: Only sliced texture inputs carry slice metadata.
    //@cg-expect-error
    if (input.texData != null && input.texData.slice != null &&
        input.texData.slice.flatOffset > 0) {
      shapeInfo.flatOffset = input.texData.slice.flatOffset;
    }
    return {name: shaderEntry(program.variableNames, i), shapeInfo};
  });
  const inShapeInfos = inputInfos.map(x => x.shapeInfo);
  const outShapeInfo: ShapeInfo = {
    logicalShape: output.shape,
    texShape: requireTextureShape(output.texData),
    isUniform: false,
    isPacked: textureIsPacked(output.texData),
    flatOffset: null
  };
  const source = shader_compiler.makeShader(inputInfos, outShapeInfo, program);
  const fragmentShader = createFragmentShader(gpgpu.gl, source);
  const webGLProgram = gpgpu.createProgram(fragmentShader);

  if (!env().get('ENGINE_COMPILE_ONLY')) {
    gpgpu.buildVao(webGLProgram);
    return {
      program,
      fragmentShader,
      source,
      webGLProgram,
      inShapeInfos,
      outShapeInfo,
      ...getUniformLocations(gpgpu, program, webGLProgram)
    };
  } else {
    return {
      program,
      fragmentShader,
      source,
      webGLProgram,
      inShapeInfos,
      outShapeInfo,
      variablesLocations: null,
      customUniformLocations: null,
      infLoc: null,
      nanLoc: null,
      outShapeLocation: null,
      outShapeStridesLocation: null,
      outTexShapeLocation: null
    };
  }
}

export function getUniformLocations(
    gpgpu: GPGPUContext, program: GPGPUProgram,
    webGLProgram: WebGLProgram) {
  const {enableShapeUniforms = false} = program;
  const variablesLocations: GPGPUVariableLocations[] = [];
  const customUniformLocations: WebGLUniformLocation[] = [];
  let outShapeLocation: WebGLUniformLocation;
  let outTexShapeLocation: WebGLUniformLocation;
  let outShapeStridesLocation: WebGLUniformLocation;
  let infLoc: WebGLUniformLocation = null;
  let nanLoc: WebGLUniformLocation = null;

  // Add special uniforms (NAN, INFINITY)
  nanLoc = gpgpu.getUniformLocation(webGLProgram, 'NAN', false);
  if (env().getNumber('WEBGL_VERSION') === 1) {
    infLoc = gpgpu.getUniformLocation(webGLProgram, 'INFINITY', false);
  }

  // Add user-defined uniforms
  const shouldThrow = false;
  for (const varName of program.variableNames) {
    const varLocs: GPGPUVariableLocations = {
      name: varName,
      uniform: gpgpu.getUniformLocation(webGLProgram, varName, shouldThrow),
      offset: gpgpu.getUniformLocation(
          webGLProgram, `offset${varName}`, shouldThrow),
    };
    if (enableShapeUniforms) {
      varLocs.shape = gpgpu.getUniformLocation(
          webGLProgram, `${varName}Shape`, shouldThrow);
      varLocs.texShape = gpgpu.getUniformLocation(
          webGLProgram, `${varName}TexShape`, shouldThrow);
    }

    variablesLocations.push(varLocs);
  }

  if (enableShapeUniforms) {
    outShapeLocation =
        gpgpu.getUniformLocation(webGLProgram, 'outShape', shouldThrow);
    outShapeStridesLocation =
        gpgpu.getUniformLocation(webGLProgram, 'outShapeStrides', shouldThrow);
    outTexShapeLocation =
        gpgpu.getUniformLocation(webGLProgram, 'outTexShape', shouldThrow);
  }

  // CG305: Custom uniform setup is conditional on program declarations.
  //@cg-expect-error
  if (program.customUniforms) {
    for (const d of program.customUniforms) {
      customUniformLocations.push(
          gpgpu.getUniformLocation(webGLProgram, d.name, shouldThrow));
    }
  }

  return {
    variablesLocations,
    customUniformLocations,
    infLoc,
    nanLoc,
    outShapeLocation,
    outShapeStridesLocation,
    outTexShapeLocation
  };
}

function validateBinaryAndProgram(
    shapeInfos: ShapeInfo[], inputs: TensorData[]) {
  if (shapeInfos.length !== inputs.length) {
    throw Error(
        `Binary was compiled with ${shapeInfos.length} inputs, but ` +
        `was executed with ${inputs.length} inputs`);
  }

  shapeInfos.forEach((s, i) => {
    const shapeA = s.logicalShape;
    const input = shaderEntry(inputs, i);
    const shapeB = input.shape;

    if (!util.arraysEqual(shapeA, shapeB)) {
      throw Error(
          `Binary was compiled with different shapes than ` +
          `the current args. Shapes ${shapeA} and ${shapeB} must match`);
    }
    // The input is uploaded as uniform.
    if (s.isUniform && input.isUniform) {
      return;
    }

    const texShapeA = s.texShape;
    const texShapeB = input.isUniform ? null : requireTextureShape(input.texData);
    if (!util.arraysEqual(texShapeA, texShapeB)) {
      throw Error(
          `Binary was compiled with different texture shapes than the` +
          ` current args. Shape ${texShapeA} and ${texShapeB} must match`);
    }
  });
}

/** A linked uniform may be optimized out (null), but must have a slot. */
export function requiredCustomUniformLocation(
    binary: GPGPUBinaryLocations, index: number): WebGLUniformLocation|null {
  const locations = util.requiredProperty(binary, 'customUniformLocations',
      () => new Error('Shader custom uniform locations are not available.'));
  // CG305: Uniform location lookup explicitly validates missing indexed locations below.
  //@cg-expect-error
  const location = locations[index];
  // CG305: Undefined location means missing entry, distinct from an optimized-out null location.
  //@cg-expect-error
  if (location === undefined) {
    throw new Error(`Missing custom uniform location at index ${index}.`);
  }
  return location;
}

export function runProgram<T extends Tensor, K extends Tensor>(
    gpgpu: GPGPUContext, binary: GPGPUBinary, inputs: TensorData[],
    // CG305: Programs with no custom uniforms need not supply values.
    //@cg-expect-error
    output: TensorData, customUniformValues?: number[][]): void {
  const {enableShapeUniforms = false, packedInputs = false} = binary.program;
  if (!enableShapeUniforms) {
    validateBinaryAndProgram(binary.inShapeInfos, inputs);
    validateBinaryAndProgram([binary.outShapeInfo], [output]);
  }

  const outTex = requireTexture(output.texData);
  const outTexShape = requireTextureShape(output.texData);
  if (textureIsPacked(output.texData)) {
    gpgpu.setOutputPackedMatrixTexture(
        outTex.texture, outTexShape[0], outTexShape[1]);
  } else {
    gpgpu.setOutputMatrixTexture(
        outTex.texture, outTexShape[0], outTexShape[1]);
  }
  gpgpu.setProgram(binary.webGLProgram);
  gpgpu.bindVertexArray(binary.webGLProgram.vao);

  // Set special uniforms (NAN, INFINITY)
  if ((env().getNumber('WEBGL_VERSION') === 1) && (binary.infLoc !== null)) {
      gpgpu.gl.uniform1f(binary.infLoc, Infinity);
    }
  if (binary.nanLoc !== null) {
    gpgpu.gl.uniform1f(binary.nanLoc, NaN);
  }

  // Set user-defined inputs
  for (let i = 0; i < inputs.length; ++i) {
    const input = shaderEntry(inputs, i);
    const {
      uniform: varLoc,
      offset: varOffsetLoc,
      // CG305: An input can omit its shape uniform location.
      //@cg-expect-error
      shape: varShapeLoc,
      // CG305: An input can omit its texture shape uniform location.
      //@cg-expect-error
      texShape: varTexShapeLoc,
    } = shaderEntry(util.requiredProperty(binary, 'variablesLocations',
        () => new Error('Shader variable locations are not available.')), i);

    if (varShapeLoc) {
      const {uniformShape} = shader_compiler.getUniformInfoFromShape(
          packedInputs, input.shape, requireTextureShape(input.texData));
      switch (uniformShape.length) {
        case 1:
          gpgpu.gl.uniform1iv(varShapeLoc, new Int32Array(uniformShape));
          break;
        case 2:
          gpgpu.gl.uniform2iv(varShapeLoc, new Int32Array(uniformShape));
          break;
        case 3:
          gpgpu.gl.uniform3iv(varShapeLoc, new Int32Array(uniformShape));
          break;
        case 4:
          gpgpu.gl.uniform4iv(varShapeLoc, new Int32Array(uniformShape));
          break;
        default:
          break;
      }
    }

    if (varTexShapeLoc) {
      const [rows, columns] = requireTextureShape(input.texData);
      gpgpu.gl.uniform2i(varTexShapeLoc, rows, columns);
    }

    if (varLoc == null) {
      // The compiler inferred that this variable is not used in this shader.
      continue;
    }

    if (input.isUniform) {
      uploadUniformInput(gpgpu, varLoc, input);
      continue;
    }

    // A sliced tensor can share a backing texture with its unsliced source.
    // CG305: Only sliced textures with an offset uniform need an offset update.
    //@cg-expect-error
    if (input.texData.slice != null && varOffsetLoc != null) {
      gpgpu.gl.uniform1i(varOffsetLoc, input.texData.slice.flatOffset);
    }

    gpgpu.setInputMatrixTexture(requireTexture(input.texData).texture, varLoc, i);
  }

  // CG305: Output shape uniform location may be absent.
  //@cg-expect-error
  const outShapeLoc = binary.outShapeLocation;
  if (outShapeLoc) {
    switch (output.shape.length) {
      case 1:
        gpgpu.gl.uniform1iv(outShapeLoc, new Int32Array(output.shape));
        break;
      case 2:
        gpgpu.gl.uniform2iv(outShapeLoc, new Int32Array(output.shape));
        break;
      case 3:
        gpgpu.gl.uniform3iv(outShapeLoc, new Int32Array(output.shape));
        break;
      case 4:
        gpgpu.gl.uniform4iv(outShapeLoc, new Int32Array(output.shape));
        break;
      default:
        break;
    }
  }
  // CG305: Output stride uniform location may be absent.
  //@cg-expect-error
  if (binary.outShapeStridesLocation) {
    const strides = util.computeStrides(output.shape);
    switch (output.shape.length) {
      case 2:
        gpgpu.gl.uniform1iv(
            binary.outShapeStridesLocation, new Int32Array(strides));
        break;
      case 3:
        gpgpu.gl.uniform2iv(
            binary.outShapeStridesLocation, new Int32Array(strides));
        break;
      case 4:
        gpgpu.gl.uniform3iv(
            binary.outShapeStridesLocation, new Int32Array(strides));
        break;
      default:
        break;
    }
  }
  // CG305: Output texture shape location may be absent.
  //@cg-expect-error
  if (binary.outTexShapeLocation) {
    gpgpu.gl.uniform2i(
        binary.outTexShapeLocation, outTexShape[0], outTexShape[1]);
  }

  // CG305: Custom uniforms are uploaded only when declarations and values are present.
  //@cg-expect-error
  if (binary.program.customUniforms && customUniformValues) {
    for (let i = 0; i < binary.program.customUniforms.length; ++i) {
      const d = shaderEntry(binary.program.customUniforms, i);
      const customLoc = requiredCustomUniformLocation(binary, i);
      const customValue = shaderEntry(customUniformValues, i);
      switch (d.type) {
        case 'float':
          gpgpu.gl.uniform1fv(customLoc, customValue);
          break;
        case 'vec2':
          gpgpu.gl.uniform2fv(customLoc, customValue);
          break;
        case 'vec3':
          gpgpu.gl.uniform3fv(customLoc, customValue);
          break;
        case 'vec4':
          gpgpu.gl.uniform4fv(customLoc, customValue);
          break;
        case 'int':
          gpgpu.gl.uniform1iv(customLoc, customValue);
          break;
        case 'ivec2':
          gpgpu.gl.uniform2iv(customLoc, customValue);
          break;
        case 'ivec3':
          gpgpu.gl.uniform3iv(customLoc, customValue);
          break;
        case 'ivec4':
          gpgpu.gl.uniform4iv(customLoc, customValue);
          break;
        default:
          throw Error(`uniform type ${d.type} is not supported yet.`);
      }
    }
  }
  gpgpu.executeProgram();
}

/** Rank-specific shader cache discriminators; keep geometry separate from key assembly. */
export function shaderKeyShapeFlags(
    uniformShape: number[], texShape: [number, number], packed: boolean):
    {rank1: string, rank2: string, rank34: string} {
  if (uniformShape.length === 1 && packed) {
    const rows = Math.ceil(texShape[0] / 2);
    const columns = Math.ceil(texShape[1] / 2);
    return {rank1: `${rows > 1}_${columns > 1}`, rank2: '', rank34: ''};
  }
  if (uniformShape.length === 2 && !packed) {
    const rows = shaderEntry(uniformShape, 0);
    const columns = shaderEntry(uniformShape, 1);
    return {rank1: '', rank2: `${rows > 1}_${columns > 1}`, rank34: ''};
  }
  if (uniformShape.length > 2 && !packed) {
    const strides = util.computeStrides(uniformShape);
    const first = shaderEntry(strides, 0);
    const last = shaderEntry(strides, strides.length - 1);
    return {rank1: '', rank2: '', rank34: `${first === texShape[1]}_${last === texShape[1]}`};
  }
  return {rank1: '', rank2: '', rank34: ''};
}

/** Upload a tensor represented by CPU values rather than a GPU texture. */
function uploadUniformInput(
    gpgpu: GPGPUContext, location: WebGLUniformLocation,
    input: TensorData): void {
  const values = util.requiredProperty(input, 'uniformValues',
      () => new Error('Uniform tensor values are not available.'));
  const size = util.sizeFromShape(input.shape);
  if (size < 2) {
    // Preserve WebGL's NaN conversion for an empty scalar uniform.
    const value = size === 0 ? NaN : util.requiredNumericEntry(values, 0);
    gpgpu.gl.uniform1f(location, value);
    return;
  }
  const floats = values instanceof Float32Array ? values : new Float32Array(values);
  gpgpu.gl.uniform1fv(location, floats);
}

export function makeShaderKey(
    program: GPGPUProgram, inputs: TensorData[], output: TensorData): string {
  const {enableShapeUniforms = false, packedInputs = false} = program;
  let keyInputs = '';
  inputs.concat(output).forEach(x => {
    // CG305: Only sliced textures carry offset metadata.
    //@cg-expect-error
    const hasOffset = x.texData != null && x.texData.slice != null &&
        x.texData.slice.flatOffset > 0;
    // TODO: Remove the condition of !x.isUniform.
    if (enableShapeUniforms && !x.isUniform) {
      const xTexShape = requireTextureShape(x.texData);
      const {useSqueezeShape, uniformShape, keptDims} =
          shader_compiler.getUniformInfoFromShape(
              packedInputs, x.shape, xTexShape);
      const {rank1, rank2, rank34} = shaderKeyShapeFlags(
          uniformShape, xTexShape, packedInputs);
      const xRank = x.shape.length;
      const isLogicalShapTexShapeEqual =
          uniformShape.length === 2 && util.arraysEqual(x.shape, xTexShape);
      const isScalar = util.sizeFromShape(x.shape) === 1;
      const broadcastDims =
          backend_util.getBroadcastDims(x.shape, output.shape);
      const matchingTexShape = !packedInputs &&
          xRank === output.shape.length &&
          util.arraysEqual(xTexShape, requireTextureShape(output.texData));
      const isTexShapeGreaterThanOne =
          packedInputs || uniformShape.length > 2 ?
          '' :
          `${xTexShape[0] > 1}_${xTexShape[1] > 1}`;
      // These key components are needed due to shader_compiler is embedding
      // them in the shader.
      // |xRank| is used to determine the coords length. See
      // get[Packed]SamplerAtOutputCoords.
      // |matchingTexShape| is used to determine whether going to an
      // optimization path in getSamplerAtOutputCoords.
      // |useSqueezeShape| is extracted from squeezeInputInfo of
      // getSampler[2|3|4]D/getPackedSampler3D.
      // |isScalar| is extracted from isInputScalar/isOutputScalar in
      // getPackedSamplerAtOutputCoords.
      // |broadcastDims| is extracted from get[Packed]SamplerAtOutputCoords.
      // |isLogicalShapTexShapeEqual| is used in
      // getOutput[Packed]2DCoords/get[Packed]Sampler2D.
      // |rank1| is used in getOutputPacked1DCoords.
      // |rank2| is used in getOutput2DCoords.
      // |rank34| is used in getSampler3D/getSampler4D.
      // |isTexShapeGreaterThanOne| are used in
      // getSampler[Scalar|1D|2D]/getOutput1DCoords.
      keyInputs += `${xRank}_${matchingTexShape}_${
          useSqueezeShape ? keptDims : ''}_${uniformShape.length}_${isScalar}_${
          broadcastDims}_${isLogicalShapTexShapeEqual}_${rank1}_${rank2}_${
          rank34}_${isTexShapeGreaterThanOne}_${hasOffset}`;
    } else {
      const texShape = x.isUniform ? 'uniform' : requireTextureShape(x.texData);
      keyInputs += `${x.shape}_${texShape}_${hasOffset}`;
    }
  });
  const keyUserCode = program.userCode;
  let key = program.constructor.name;
  // Fast string concat. See https://jsperf.com/string-concatenation/14.
  key += '_' + keyInputs + '_' + keyUserCode +
      `${env().getNumber('WEBGL_VERSION')}`;
  return key;
}

export function useShapeUniforms(rank: number) {
  // TODO: Remove the limitaion of rank <= 4.
  return env().getBool('WEBGL_USE_SHAPES_UNIFORMS') && rank <= 4;
}
