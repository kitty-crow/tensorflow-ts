/**
 * @license
 * Copyright 2022 Google LLC. All Rights Reserved.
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

import {backend_util, DataType, DataTypeMap, env, Rank, TensorInfo, util} from '@tensorflow/tfjs-core';

import {symbolicallyComputeStrides} from './shader_util';

export enum PixelsOpType {
  FROM_PIXELS,
  DRAW
}

export interface WebGPUProgram {
  // Whether to use atomic built-in functions.
  // CG305: Programs without atomic writes omit the atomic flag.
  //@cg-expect-error
  atomic?: boolean;
  // dispatch specifies geometry of thread groups - derived from dispatchLayout.
  dispatch: [number, number, number];
  // dispatchLayout enumerates how tensor dimensions are distributed among
  // dispatch x,y,z dimensions.
  // CG305: One-dimensional dispatch may omit y and z axes.
  //@cg-expect-error
  dispatchLayout: {x: number[], y?: number[], z?: number[]};
  // By default, the output data component is 1.
  // CG305: Scalar output programs need not set an output component count.
  //@cg-expect-error
  outputComponent?: number;
  outputShape: number[];
  // CG305: Non-pixel programs omit pixel operation type.
  //@cg-expect-error
  pixelsOpType?: PixelsOpType;
  // The unique key to distinguish different shader source code.
  shaderKey: string;
  // Whether to use output size for bounds checking.
  // CG305: Programs may omit the size uniform.
  //@cg-expect-error
  size?: boolean;
  // CG305: Programs without additional uniforms omit the uniform declaration.
  //@cg-expect-error
  uniforms?: string;
  variableNames: string[];
  // Describe each variable's component and must have one-one mapping with
  // variableNames. If not set, all variables component will be same with output
  // component member.
  // CG305: Scalar input programs may omit component counts.
  //@cg-expect-error
  variableComponents?: number[];
  // workgroupSize.x * workgroupSize.y * workgroupSize.z = the number of threads
  // in a thread group. Individual dimensions determines thread layout within
  // the group.
  workgroupSize: [number, number, number];
  // Size of register cache in one dimension (assumes square cache).
  // Each thread writes to workPerThread * workPerThread locations in the output
  // buffer.
  // CG305: Programs can use the default work per thread.
  //@cg-expect-error
  workPerThread?: number;
  // CG305: A not-yet-compiled program has no pipeline.
  //@cg-expect-error
  pipeline?: GPUComputePipeline|Promise<GPUComputePipeline>;
  getUserCode: () => string;
}

export const compileProgram =
    (device: GPUDevice, program: WebGPUProgram, inputsData: InputInfo[],
     output: TensorInfo, parallelCompilation: boolean): GPUComputePipeline|
    Promise<GPUComputePipeline> => {
      const outputData = {dtype: output.dtype, shape: output.shape};
      const source = makeShader(inputsData, outputData, program);
      const module = device.createShaderModule(
          {code: source, label: program.constructor.name});

      const printShaderString = env().get('WEBGPU_PRINT_SHADER') as string;
      if (shouldPrintShader(printShaderString, program.shaderKey)) {
        console.group(program.shaderKey);
        console.debug(source);
        console.groupEnd();
      }

      if (parallelCompilation) {
        return device.createComputePipelineAsync({
          compute: {module, entryPoint: '_start'},
          label: program.constructor.name,
          layout: 'auto'
        });
      } else {
        return device.createComputePipeline({
          compute: {module, entryPoint: '_start'},
          label: program.constructor.name,
          layout: 'auto'
        });
      }
    };

export const typeSnippet = (component: number, type = 'f32') => {
  switch (component) {
    case 1:
      return `${type}`;
    case 2:
      return `vec2<${type}>`;
    case 3:
      return `vec3<${type}>`;
    case 4:
      return `vec4<${type}>`;
    default:
      throw new Error(`${component}-component ${type} is not supported.`);
  }
};

export function getCoordsDataType(rank: number): string {
  if (rank <= 1) {
    return 'i32';
  }
  switch (rank) {
    case 2: {
      return `vec2<i32>`;
    }
    case 3: {
      return `vec3<i32>`;
    }
    case 4: {
      return `vec4<i32>`;
    }
    case 5: {
      return `vec5`;
    }
    case 6: {
      return `vec6`;
    }
    default: {
      throw Error(`GPU for rank ${rank} is not yet supported`);
    }
  }
}

/** Map the six supported shader-coordinate components in storage order.
 * Ranks above four use the custom vec5/vec6 fields u and v, not WGSL swizzles.
 */
export function getCoordsXYZ(index: number): string {
  switch (index) {
    case 0: {
      return 'x';
    }
    case 1: {
      return 'y';
    }
    case 2: {
      return 'z';
    }
    case 3: {
      return 'w';
    }
    case 4: {
      return 'u';
    }
    case 5: {
      return 'v';
    }
    default: {
      throw Error(`Index ${index} is not yet supported`);
    }
  }
}

export function getMainHeaderString(): string;
export function getMainHeaderString(index: string): string;
export function getMainHeaderString(...params: string[]): string {
  let snippet: string;
  switch (params.length) {
    case 0:
      snippet = `
        fn main()
      `;
      break;
    case 1: {
      const [index = 'undefined'] = params;
      snippet = `
        fn main(${index} : i32)
      `;
      break;
    }
    default:
      throw Error('Unreachable');
  }
  return snippet;
}

export function getStartHeaderString(
    useGlobalIndex: boolean, program: WebGPUProgram): string {
  let snippet: string;
  snippet = `
     ${getWorkgroupSizeString(program)}
      fn _start(@builtin(local_invocation_id) LocalId : vec3<u32>,
                @builtin(global_invocation_id) GlobalId : vec3<u32>,
                @builtin(local_invocation_index) LocalIndex: u32,
                @builtin(workgroup_id) WorkgroupId : vec3<u32>,
                @builtin(num_workgroups) NumWorkgroups : vec3<u32>) {
        localId = LocalId;
        localIndex = LocalIndex;
        globalId = GlobalId;
        numWorkgroups = NumWorkgroups;
        workgroupId = WorkgroupId;
        ${useGlobalIndex ? `main(getGlobalIndex());` : `main();`};
      }
    `;
  return snippet;
}

export function getWorkgroupSizeString(program: WebGPUProgram): string {
  return `
  @compute @workgroup_size(${program.workgroupSize[0]}, ${
      program.workgroupSize[1]}, ${program.workgroupSize[2]})
`;
}

function makeShader(
    inputInfo: InputInfo[], outputData: {dtype: DataType, shape: number[]},
    program: WebGPUProgram): string {
  const prefixSnippets: string[] = [];
  const flatWorkgroupSize = program.workgroupSize[0] *
      program.workgroupSize[1] * program.workgroupSize[2];
  // CG305: The output component count defaults to one.
  //@cg-expect-error
  const outputComponent = program.outputComponent || 1;
  program.outputComponent = outputComponent;
  const inputAt = (index: number): InputInfo => {
    const input = util.requiredProperty(inputInfo, index,
        () => new Error(`Missing WebGPU shader input ${index}.`));
    return input;
  };
  const componentAt = (index: number): number => {
    // CG305: Input component counts may use scalar defaults.
    //@cg-expect-error
    const components = program.variableComponents;
    return components ? backend_util.requiredDimension(components, index) :
                        outputComponent;
  };
  prefixSnippets.push(`

      var<private> localId: vec3<u32>;
      var<private> localIndex: u32;
      var<private> globalId: vec3<u32>;
      var<private> numWorkgroups: vec3<u32>;
      var<private> workgroupId: vec3<u32>;

      // Only used when the y/z dimension of workgroup size is 1.
      fn getGlobalIndex() -> i32 {
        ${
      isFlatDispatch(program) ?
          `  return i32(globalId.x);` :
          `  return i32((workgroupId.z * numWorkgroups.x * numWorkgroups.y +
                workgroupId.y * numWorkgroups.x + workgroupId.x) * ${
              flatWorkgroupSize}u +
                localIndex);
        `}
      }
    `);

  // CG305: Pixel-specific code is conditional on an explicit pixel operation type.
  //@cg-expect-error
  if (program.pixelsOpType != null) {
    const inoutSnippet = program.pixelsOpType === PixelsOpType.FROM_PIXELS ?
        `@group(0) @binding(0) var<storage, read_write> result: array<${
            dataTypeToGPUType(outputData.dtype, outputComponent)}>;` :
        `@group(0) @binding(1) var<storage, read> inBuf : array<${
            dataTypeToGPUType(inputAt(0).dtype, outputComponent)}>;`;
    const outShapeStridesType =
        outputData.shape.length === 3 ? 'vec2<i32>' : 'i32';
    prefixSnippets.push(`
        struct Uniform {
          outShapeStrides : ${outShapeStridesType},
          size            : i32,
          numChannels     : i32,
          alpha           : f32,
        };

        ${inoutSnippet}
        @group(0) @binding(2) var<uniform> uniforms: Uniform;
      `);
    const useGlobalIndex = isFlatDispatchLayout(program);
    return [
      commonSnippet,
      prefixSnippets.join('\n'),
      getCoordsFromIndexSnippet(outputData.shape),
      program.getUserCode(),
      getStartHeaderString(useGlobalIndex, program),
    ].join('\n');
  }

  let stridesLength: number;
  let stridesDataType: string;
  let uniformDeclaration = 'struct Uniforms { NAN : f32, INFINITY : f32, ';
  program.variableNames.forEach((x, i) => {
    const perDataType = getCoordsDataType(inputAt(i).shape.length);
    uniformDeclaration +=
        `${x.charAt(0).toLowerCase() + x.slice(1)}Shape : ${perDataType}, `;
    stridesLength = inputAt(i).shape.length - 1;
    stridesDataType = getCoordsDataType(stridesLength);
    uniformDeclaration +=
        `${x.charAt(0).toLowerCase() + x.slice(1)}ShapeStrides: ${
            stridesDataType}, `;
  });
  const outputDataType = getCoordsDataType(outputData.shape.length);
  uniformDeclaration += `outShape : ${outputDataType}, `;
  stridesLength = outputData.shape.length - 1;
  stridesDataType = getCoordsDataType(stridesLength);
  uniformDeclaration += `
         outShapeStrides: ${stridesDataType}, `;

  // CG305: Size uniforms are emitted only when requested.
  //@cg-expect-error
  if (program.size) {
    uniformDeclaration += 'size : i32, ';
  }

  // CG305: Additional uniforms are emitted only when present.
  //@cg-expect-error
  if (program.uniforms) {
    uniformDeclaration += program.uniforms;
  }
  uniformDeclaration += '};';
  uniformDeclaration = insertAlignment(uniformDeclaration);

  prefixSnippets.push(uniformDeclaration);

  // Output buffer.
  // CG305: Atomic shader code is emitted only when requested.
  //@cg-expect-error
  if (program.atomic) {
    prefixSnippets.push(`
      @group(0) @binding(0) var<storage, read_write> result: array<atomic<i32>>;
    `);
  } else {
    prefixSnippets.push(`
      @group(0) @binding(0) var<storage, read_write> result: array<${
        dataTypeToGPUType(outputData.dtype, outputComponent)}>;
    `);
  }
  program.variableNames.forEach((x, i) => {
    prefixSnippets.push(`
      @group(0) @binding(${1 + i}) var<storage, read> ${x}: array<${
        dataTypeToGPUType(inputAt(i).dtype, componentAt(i))}>;
        `);
  });

  if (uniformDeclaration !== '') {
    prefixSnippets.push(`
      @group(0) @binding(${
        1 + program.variableNames.length}) var<uniform> uniforms: Uniforms;
      `);
  }

  const coordsSnippet =
      getOutputCoordsSnippet(outputData.shape, program.dispatchLayout);

  const sources = [
    commonSnippet, prefixSnippets.join('\n') + isInfSnippet,
    getCoordsFromIndexSnippet(outputData.shape), coordsSnippet,
    getOutputIndexFromCoordsSnippet(outputData.shape.length)
  ];
  // CG305: Absent atomic flag selects ordinary shader code.
  //@cg-expect-error
  if (!program.atomic) {
    sources.push(setOutputSnippet(
        outputData.shape, outputData.dtype, outputComponent));
  }

  program.variableNames.forEach((x, i) => {
    sources.push(`${getCoordsFromIndexSnippet(inputAt(i).shape, x)}`);
  });

  const inputSnippet =
      inputInfo
          .map(
              (x, i) => getInputSnippet(
                  x, outputData.shape,
                  componentAt(i),
                  program.dispatchLayout.x.length === outputData.shape.length))
          .join('\n');
  sources.push(inputSnippet);
  sources.push(program.getUserCode());
  const useGlobalIndex = isFlatDispatchLayout(program);
  sources.push(getStartHeaderString(useGlobalIndex, program));
  const source = sources.join('\n');
  return source;
}

export function makeShaderKey<R extends Rank>(
    program: WebGPUProgram, inputsData: InputInfo[],
    output: TensorInfo): string {
  let key = program.shaderKey;
  // CG305: Pixel-specific code is conditional on pixel operation type.
  //@cg-expect-error
  if (program.pixelsOpType != null) {
    return key;
  }

  const shapes: number[][] = [];
  const types: Array<keyof DataTypeMap> = [];
  inputsData.forEach(element => {
    shapes.push(element.shape);
    types.push(element.dtype);
  });
  shapes.push(output.shape);
  types.push(output.dtype);

  const broadcastDims =
      inputsData.map(d => backend_util.getBroadcastDims(d.shape, output.shape));
  const inputShapesEqualsOutShape =
      inputsData.map(d => util.arraysEqual(d.shape, output.shape)).join('_');
  const broadcastDimsKey = broadcastDims.map(d => d.join('_')).join(';');

  const flatDispatchString = isFlatDispatch(program) ? 'flatDispatch' : '';

  key += '_' + (program.workgroupSize ? program.workgroupSize.join(',') : '') +
      shapes.map(shape => shape.length).join(',') + types.join(',') +
      program.variableNames.join(',') + broadcastDimsKey +
      inputShapesEqualsOutShape + flatDispatchString;

  return key;
}

const commonSnippet = `
  struct vec5 {x: i32, y: i32, z: i32, w: i32, u: i32};
  struct vec6 {x: i32, y: i32, z: i32, w: i32, u: i32, v: i32};

  // Checks whether coordinates lie within the bounds of the shape.
  fn coordsInBounds2D(coord : vec2<i32>, shape : vec2<i32>) -> bool {
    return all(coord >= vec2<i32>(0)) && all(coord < shape);
  }
  fn coordsInBounds3D(coord : vec3<i32>, shape : vec3<i32>) -> bool {
    return all(coord >= vec3<i32>(0)) && all(coord < shape);
  }
  fn coordsInBounds4D(coord : vec4<i32>, shape : vec4<i32>) -> bool {
    return all(coord >= vec4<i32>(0)) && all(coord < shape);
  }

  fn getIndexFromCoords1D(coord : i32, shape : i32) -> i32 {
    return coord;
  }
  fn getIndexFromCoords2D(coords : vec2<i32>, shape : vec2<i32>) -> i32 {
    return dot(coords, vec2<i32>(shape.y, 1));
  }
  fn getIndexFromCoords3D(coords : vec3<i32>, shape : vec3<i32>) -> i32 {
    return dot(coords, vec3<i32>(shape.y * shape.z, shape.z, 1));
  }
  fn getIndexFromCoords4D(coords : vec4<i32>, shape : vec4<i32>) -> i32 {
    return dot(coords, vec4<i32>(
        shape.y * shape.z * shape.w, shape.z * shape.w, shape.w, 1));
  }
  fn getIndexFromCoords5D(coords : vec5, shape : vec5) -> i32 {
    let shapeStrides: vec5 = vec5(shape.y * shape.z * shape.w * shape.u, shape.z * shape.w * shape.u, shape.w * shape.u, shape.u, 1);
    return coords.x*shapeStrides.x + coords.y*shapeStrides.y + coords.z*shapeStrides.z + coords.w*shapeStrides.w + coords.u*shapeStrides.u;
  }
  fn getIndexFromCoords6D(coords : vec6, shape : vec6) -> i32 {
    let shapeStrides: vec6 = vec6(shape.y * shape.z * shape.w * shape.u * shape.v, shape.z * shape.w * shape.u * shape.v, shape.w * shape.u * shape.v, shape.u * shape.v, shape.v, 1);
    return coords.x*shapeStrides.x + coords.y*shapeStrides.y + coords.z*shapeStrides.z + coords.w*shapeStrides.w + coords.u*shapeStrides.u + coords.v*shapeStrides.v;
  }

  // NaN defination in IEEE 754-1985 is :
  //   - sign = either 0 or 1.
  //   - biased exponent = all 1 bits.
  //   - fraction = anything except all 0 bits (since all 0 bits represents infinity).
  // https://en.wikipedia.org/wiki/IEEE_754-1985#Representation_of_non-numbers
  fn isnan(val: f32) -> bool {
    let floatToUint: u32 = bitcast<u32>(val);
    return (floatToUint & 0x7fffffffu) > 0x7f800000u;
  }
  fn isnanVec4(val : vec4<f32>) -> vec4<bool> {
    let floatToUint: vec4<u32> = bitcast<vec4<u32>>(val);
    return (floatToUint & vec4<u32>(0x7fffffffu)) > vec4<u32>(0x7f800000u);
  }
`;

const isInfSnippet = `
  fn isinf(val: f32) -> bool {
    return abs(val) == uniforms.INFINITY;
  }
`;

type InputInfo = {
  dtype: DataType; shape: number[]; name: string;
};

/**
 * Derives logical coordinates from a flat index. Performs integer division
 * with each stride and decrements the index until the index equals the final
 * dimension coordinate.
 */
export function getCoordsFromIndexSnippet(shape: number[], name = ''): string {
  const rank = shape.length;
  const funcName = name !== '' ?
      `get${name.charAt(0).toUpperCase() + name.slice(1)}CoordsFromIndex` :
      'getCoordsFromIndex';
  const stridesName = name !== '' ?
      `${name.charAt(0).toLowerCase() + name.slice(1)}ShapeStrides` :
      `outShapeStrides`;

  if (rank <= 1) {
    return `fn ${funcName}(index : i32) -> i32 { return index; }`;
  }

  const strides = util.computeStrides(shape);
  const dtype = getCoordsDataType(rank);

  const coords: string[] = [];
  for (let i = 0; i < rank; i++) {
    coords.push(`d${i}`);
  }

  if (strides.length === 1) {
    return `    fn ${funcName}(index : i32) -> vec2<i32> {
      let d0 = index / uniforms.${
        stridesName}; let d1 = index - d0 * uniforms.${stridesName};
      return vec2<i32>(d0, d1);
    }`;
  }
  const snippet = 'var index2 = index;' +
      strides
          .map((_, i) => {
            const coord = `d${i}`;
            const line1 = `let ${coord} = index2 / uniforms.${
                stridesName}.${getCoordsXYZ(i)}`;
            const line2 = i === strides.length - 1 ?
                `let d${i + 1} = index2 - ${coord} * uniforms.${
                    stridesName}.${getCoordsXYZ(i)}` :
                `index2 = index2 - ${coord} * uniforms.${stridesName}.${
                    getCoordsXYZ(i)}`;
            return `${line1}; ${line2};`;
          })
          .join('');

  return `
    fn ${funcName}(index : i32) -> ${dtype} {
      ${snippet}
      return ${dtype}(${coords.join(',')});
    }
  `;
}

function getInputAtCoordsSnippet(
    inputInfo: InputInfo, component: number): string {
  const texName = inputInfo.name;
  const rank = inputInfo.shape.length;
  const type = getCoordsDataType(rank);
  const funcName = 'get' + texName.charAt(0).toUpperCase() + texName.slice(1);
  const dims = ['d0', 'd1', 'd2', 'd3', 'd4', 'd5'].slice(0, rank);
  const inputs = dims.map(d => `${d} : i32`).join(', ');

  if (rank < 1) {
    return `
      fn ${funcName}() -> ${typeSnippet(component)} {
        return ${typeSnippet(component)}(${texName}[0]);
      }
    `;
  }

  const shapeStr =
      `uniforms.${texName.charAt(0).toLowerCase() + texName.slice(1)}Shape`;
  let rankStr = `${rank}D`;
  if (rank === 0) {
    rankStr = '1D';
  }

  return `
    fn ${funcName}(${inputs}) -> ${typeSnippet(component)} {
      return ${typeSnippet(component)}(${texName}[getIndexFromCoords${
      rankStr}(${type}(${dims.join(',')}),
        ${shapeStr})${component === 1 ? '' : ` / ${component}`}]);
    }
   `;
}

function getInputByOutputSnippet(
    inputInfo: InputInfo, outShape: number[], component: number,
    isFlatDispatchLayout: boolean): string {
  const texName = inputInfo.name;
  const texFuncSnippet = texName.charAt(0).toUpperCase() + texName.slice(1);

  const funcName = 'get' + texFuncSnippet + 'ByOutput';

  const inRank = inputInfo.shape.length;
  const outRank = outShape.length;
  const type = getCoordsDataType(outRank);

  // A shared linear index avoids generating coordinate conversion code.
  if (util.arraysEqual(inputInfo.shape, outShape) && isFlatDispatchLayout) {
    return `
    fn ${funcName}Index(globalIndex : i32) -> ${typeSnippet(component)} {
      return ${typeSnippet(component)}(${texName}[globalIndex]);
    }

    fn ${funcName}Coords(coords : ${type}) -> ${typeSnippet(component)} {
      return ${typeSnippet(component)}(${texName}[${
        outRank > 1 ? 'getOutputIndexFromCoords(coords)' :
                      'coords'}${component === 1 ? '' : ` / ${component}`}]);
    }
    `;
  }

  const broadcastDims =
      backend_util.getBroadcastDims(inputInfo.shape, outShape);
  const rankDiff = outRank - inRank;

  if (inRank === 0) {
    return `
    fn ${funcName}Index(globalIndex : i32) -> ${typeSnippet(component)}{
      return get${texFuncSnippet}();
    }

    fn ${funcName}Coords(coords : ${type}) -> ${typeSnippet(component)}{
      return get${texFuncSnippet}();
    }
  `;
  }
  const coordsSnippet = outRank < 2 && broadcastDims.length >= 1 ?
      'coords = 0;' :
      broadcastDims.map(d => `coords.${getCoordsXYZ(d + rankDiff)} = 0;`)
          .join('\n');
  const unpackedCoordsSnippet = outRank > 1 ?
      `${getCoordsDataType(inRank)}(${inputInfo.shape.map(
          (_s, i) => `coords.${getCoordsXYZ(i + rankDiff)}`).join(', ')})` :
      'coords';

  const shapeStr =
      `uniforms.${texName.charAt(0).toLowerCase() + texName.slice(1)}Shape`;
  const rankStr = `${inRank}D`;

  return `
  fn ${funcName}Index(globalIndex : i32) -> ${typeSnippet(component)} {
    var coords = getCoordsFromIndex(globalIndex);
    ${coordsSnippet}
    return ${typeSnippet(component)}(${texName}[getIndexFromCoords${rankStr}(${
      unpackedCoordsSnippet}, ${shapeStr})${
      component === 1 ? '' : ` / ${component}`}]);
  }

  fn ${funcName}Coords(coordsIn : ${type}) -> ${typeSnippet(component)} {
    var coords = coordsIn;
    ${coordsSnippet}
    return ${typeSnippet(component)}(${texName}[getIndexFromCoords${rankStr}(${
      unpackedCoordsSnippet}, ${shapeStr})${
      component === 1 ? '' : ` / ${component}`}]);
  }
`;
}

function getInputSnippet(
    inputInfo: InputInfo, outShape: number[], component: number,
    isFlatDispatchLayout: boolean): string {
  let res = getInputAtCoordsSnippet(inputInfo, component);

  const inShape = inputInfo.shape;
  if (inShape.length <= outShape.length) {
    res += getInputByOutputSnippet(
        inputInfo, outShape, component, isFlatDispatchLayout);
  }

  return res;
}

/**
 * Generates getOutputCoords() function that computes output coordinates
 * from dispatch geometry to reduce arithmetic.
 */
function getOutputCoordsSnippet(
    outShape: number[],
    // CG305: Dispatch layout can omit unused axes.
    //@cg-expect-error
    dispatchLayout: {x: number[], y?: number[], z?: number[]}): string {
  const {x, y = [], z = []} = dispatchLayout;

  const outRank = outShape.length;
  const rank = x.length + y.length + z.length;
  // getOutputCoords is only meaningful when the output rank is same with
  // dispatch layout rank.
  if (rank !== outRank) {
    return '';
  }

  if (x.length === outRank) {
    const dtype = getCoordsDataType(outRank);
    const snippet = `fn getOutputCoords() -> ${dtype}{
    let globalIndex = getGlobalIndex();
    return getCoordsFromIndex(globalIndex);
  }
  `;
    return snippet;
  }

  let gatherDimensionsStr = '';
  const dims = [x, y, z];

  for (const [i, arr] of dims.entries()) {

    if (arr.length === 0) {
      continue;
    }

    if (arr.length === 1) {
      gatherDimensionsStr += `let d${backend_util.requiredDimension(arr, 0)} = i32(globalId[${i}]);`;
      continue;
    }
    const strides = symbolicallyComputeStrides(arr, 'uniforms.outShape');
    gatherDimensionsStr += `var index${i} = i32(globalId[${i}]);`;
    for (let j = 0; j < strides.length; j++) {
      const axis = backend_util.requiredDimension(arr, j);
      const stride = util.requiredProperty(strides, j,
          () => new Error(`Missing WebGPU output stride ${j}.`));
      gatherDimensionsStr += `let d${axis} = index${i} / ${stride};`;
      const target = j === strides.length - 1 ?
          `let d${backend_util.requiredDimension(arr, j + 1)}` : `index${i}`;
      gatherDimensionsStr +=
          `${target} = index${i} - d${axis} * ${stride};`;
    }
  }

  const dimensions: string[] = [];
  for (let i = 0; i < rank; i++) {
    dimensions.push(`d${i}`);
  }

  const dtype = getCoordsDataType(rank);
  let snippet = `fn getOutputCoords() -> ${dtype} {
  ${gatherDimensionsStr}
`;
  if (dimensions.length === 0) {
    snippet += `return ${dtype}(0); }`;
  } else {
    snippet += `return ${dtype}(${dimensions.join(',')}); }`;
  }

  return snippet;
}

// The generated shader text is kept verbatim for each supported output rank.
const OUTPUT_INDEX_SNIPPETS: {[rank: number]: string} = {
  0: `
        fn getOutputIndexFromCoords(coords : i32) -> i32 {
          return coords;
        }
        `,
  1: `
        fn getOutputIndexFromCoords(coords : i32) -> i32 {
          return coords;
        }
        `,
  2: `
        fn getOutputIndexFromCoords(coords : vec2<i32>) -> i32 {
          return dot(coords, vec2<i32>(uniforms.outShapeStrides, 1));
        }
        `,
  3: `
        fn getOutputIndexFromCoords(coords : vec3<i32>) -> i32 {
          return dot(coords, vec3<i32>(uniforms.outShapeStrides.x, uniforms.outShapeStrides.y, 1));
        }
        `,
  4: `
        fn getOutputIndexFromCoords(coords : vec4<i32>) -> i32 {
          return dot(coords, vec4<i32>(
            uniforms.outShapeStrides.x, uniforms.outShapeStrides.y, uniforms.outShapeStrides.z, 1));
        }
        `,
  5: `
        fn getOutputIndexFromCoords(coords : vec5) -> i32 {
          return coords.x * uniforms.outShapeStrides.x +
              coords.y * uniforms.outShapeStrides.y +
              coords.z * uniforms.outShapeStrides.z +
              coords.w * uniforms.outShapeStrides.w +
              coords.u;
        }
        `,
  6: `
        fn getOutputIndexFromCoords(coords : vec6) -> i32 {
          return coords.x * uniforms.outShapeStrides.x +
              coords.y * uniforms.outShapeStrides.y +
              coords.z * uniforms.outShapeStrides.z +
              coords.w * uniforms.outShapeStrides.w +
              coords.u * uniforms.outShapeStrides.u +
              coords.v;
        }
        `,
};

function getOutputIndexFromCoordsSnippet(outRank: number): string {
  return util.requiredProperty(OUTPUT_INDEX_SNIPPETS, outRank,
      () => new Error(`Unsupported ${outRank}D shape`));
}


function isFlatDispatch(program: WebGPUProgram): boolean {
  return program.dispatch[1] === 1 && program.dispatch[2] === 1;
}

export function dataTypeToGPUType(type: DataType, component = 1) {
  if (type === 'float32') {
    return typeSnippet(component, 'f32');
  }
  if (type === 'int32' || type === 'bool') {
    return typeSnippet(component, 'i32');
  }
  throw new Error(`type ${type} is not supported.`);
}

function setOutputSnippet(
    outShape: number[], outBufferType: DataType, component: number): string {
  const outRank = outShape.length;
  const gpuType = dataTypeToGPUType(outBufferType, component);
  let snippet =
      `fn setOutputAtIndex(flatIndex : i32, value : ${typeSnippet(component)}) {
      result[flatIndex] = ${gpuType}(value);
    }

    fn setOutputAtIndexI32(flatIndex : i32, value : ${
          typeSnippet(component, 'i32')}) {
      result[flatIndex] = ${gpuType}(value);
    }
    `;
  if (outRank >= 2) {
    const dims = ['d0', 'd1', 'd2', 'd3', 'd4', 'd5'].slice(0, outRank);
    const type = getCoordsDataType(outRank);

    snippet += `
      fn setOutputAtCoords(${dims.map(d => `${d} : i32`).join(', ')}, value : ${
        typeSnippet(component)}) {
        let flatIndex = getOutputIndexFromCoords(${type}(${dims.join(', ')}));
        setOutputAtIndex(flatIndex${
        component === 1 ? '' : ` / ${component}`}, value);
      }
      fn setOutputAtCoordsI32(${
        dims.map(d => `${d} : i32`).join(', ')}, value : ${
        typeSnippet(component, 'i32')}) {
        let flatIndex = getOutputIndexFromCoords(${type}(${dims.join(', ')}));
        setOutputAtIndexI32(flatIndex${
        component === 1 ? '' : ` / ${component}`}, value);
      }
    `;
  }

  return snippet;
}

function insertAlignment(uniformShader: string) {
  // insert alignment when current pattern is vec5 or vec6
  const curInsertRe = /(\w+)\s*:\s*vec(5|6)/g;
  uniformShader = uniformShader.replace(curInsertRe, (match) => {
    return '@align(16) ' + match;
  });

  // insert alignment when previous pattern is vec5 or vec6
  const preInsertRe = /vec(5|6)\s*,\s*(\w+)/g;
  uniformShader = uniformShader.replace(preInsertRe, (_, p1: string, p2: string) => {
    return `vec${p1}, @align(16) ${p2}`;
  });
  return uniformShader;
}
function isFlatDispatchLayout(program: WebGPUProgram): boolean {
  if (program.dispatchLayout.hasOwnProperty('y') &&
      // CG305: Unused y dispatch axes may be absent.
      //@cg-expect-error
      program.dispatchLayout.y.length !== 0) {
    return false;
  }
  if (program.dispatchLayout.hasOwnProperty('z') &&
      // CG305: Unused z dispatch axes may be absent.
      //@cg-expect-error
      program.dispatchLayout.z.length !== 0) {
    return false;
  }
  return true;
}

/** Match the configured shader filter without changing comma or case semantics. */
export function shouldPrintShader(filter: string, shaderKey: string): boolean {
  if (filter === '') {
    return false;
  }
  const normalized = filter.toLowerCase();
  return normalized === 'all' ||
      normalized.split(',').some(item => shaderKey.toLowerCase().includes(item));
}
