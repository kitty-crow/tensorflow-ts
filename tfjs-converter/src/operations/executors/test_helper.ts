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

import {InputParamValue, OpMapper, ParamValue} from '../types';
import {Node} from '../types';

/** Default optional fields of an exact fused-operation dispatch expectation.
 * Each call site supplies its operation-specific inputs and overrides.
 */
export const defaultFusedDispatchFields = Object.freeze({
  // CG305: Fused dispatch assertions require an own bias field with explicit undefined when bias is omitted.
  //@cg-expect-error
  bias: undefined,
  // CG305: Fused dispatch assertions require an own activation field with explicit undefined when activation is omitted.
  //@cg-expect-error
  activation: undefined,
  // CG305: Fused dispatch assertions require an own PReLU weights field with explicit undefined when omitted.
  //@cg-expect-error
  preluActivationWeights: undefined,
  // CG305: Fused dispatch assertions require an own leaky-ReLU alpha field with explicit undefined when omitted.
  //@cg-expect-error
  leakyreluAlpha: undefined
});

export function createNumberAttr(value: number): ParamValue {
  return {value, type: 'number'};
}

export function createNumberAttrFromIndex(inputIndex: number): InputParamValue {
  return {inputIndexStart: inputIndex, type: 'number'};
}

export function createStrAttr(str: string): ParamValue {
  return {value: str, type: 'string'};
}

export function createStrArrayAttr(strs: string[]): ParamValue {
  return {value: strs, type: 'string[]'};
}

export function createBoolAttr(value: boolean): ParamValue {
  return {value, type: 'bool'};
}

export function createTensorShapeAttr(value: number[]): ParamValue {
  return {value, type: 'shape'};
}

export function createShapeAttrFromIndex(inputIndex: number): InputParamValue {
  return {inputIndexStart: inputIndex, type: 'shape'};
}

export function createNumericArrayAttr(value: number[]): ParamValue {
  return {value, type: 'number[]'};
}

export function createNumericArrayAttrFromIndex(inputIndex: number):
    InputParamValue {
  return {inputIndexStart: inputIndex, type: 'number[]'};
}

export function createBooleanArrayAttrFromIndex(inputIndex: number):
    InputParamValue {
  return {inputIndexStart: inputIndex, type: 'bool[]'};
}

export function createTensorAttr(index: number): InputParamValue {
  return {inputIndexStart: index, type: 'tensor'};
}

export function createTensorsAttr(
    index: number, paramLength: number): InputParamValue {
  return {inputIndexStart: index, inputIndexEnd: paramLength, type: 'tensors'};
}

export function createDtypeAttr(dtype: string): ParamValue {
  return {value: dtype, type: 'dtype'};
}

export function validateParam(
    // CG305: The fixture validator defaults to node.op when no operation-name override is supplied.
    //@cg-expect-error
    node: Node, opMappers: OpMapper[], tfOpName?: string) {
  const name = tfOpName ?? node.op;
  const opMapper = opMappers.find(mapper => mapper.tfOpName === name) ?? null;
  if (opMapper == null) {
    throw new Error(`No operation mapper found for '${name}'.`);
  }
  const inputs = opMapper.inputs ?? [];
  const attrs = opMapper.attrs ?? [];
  const matched = Object.entries(node.inputParams).every(([key, value]) => {
    // CG305: A missing input mapper is a valid negative fixture and must make validation fail rather than throw.
    //@cg-expect-error
    const def = inputs.find(param => param.name === key);
    return def != null && def.type === value.type &&
        // CG305: The fixture comparison distinguishes an omitted start or end from an explicit index, including zero.
        //@cg-expect-error
        def.start === value.inputIndexStart && def.end === value.inputIndexEnd;
  }) &&
      Object.entries(node.attrParams).every(([key, value]) => {
        // CG305: A missing attribute mapper is a valid negative fixture and must make validation fail rather than throw.
        //@cg-expect-error
        const def = attrs.find(param => param.name === key);
        return def != null && def.type === value.type;
      });
  if (!matched) {
    console.log('node = ', node);
    console.log('opMapper = ', opMapper);
  }
  return matched;
}

export function uncapitalize<Name extends string>(name: Name): Uncapitalize<Name> {
  return name.charAt(0).toLowerCase() + name.slice(1) as Uncapitalize<Name>;
}
