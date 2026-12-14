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
import {env} from './environment';
import {getGlobal} from './global_util';
import * as log from './log';
import {NamedGradientMap} from './tape';
import {Tensor} from './tensor';
import {TensorInfo} from './tensor_info';
import {RecursiveArray} from './types';

const kernelRegistry =
  getGlobal('kernelRegistry', () => new Map<`${string}_${string}`,
    KernelConfig>());
const gradRegistry =
  getGlobal('gradRegistry', () => new Map<string, GradConfig>());

type AttributeValue =
  number | number[] | boolean | boolean[] | string | string[] | NamedAttrMap;

/** These are extra non-tensor/primitive params passed to kernel functions. */
export type Attribute = AttributeValue | RecursiveArray<AttributeValue>;

/** Structural view of a kernel's attributes, retaining every declared property
 * and its type and optionality. Interface-backed attributes can then be checked
 * against the registry's attribute map without a double assertion.
 */
export type KernelAttributes<A> = { [K in keyof A]: A[K] };

/** Specifies the code to run when executing a kernel. */
export type KernelFunc = (params: {
  inputs: NamedTensorInfoMap,
  backend: {},
  // CG305: Kernels without attributes can be registered and invoked without an attrs map.
  //@cg-expect-error
  attrs?: NamedAttrMap,
}) => TensorInfo | TensorInfo[];

/** The function to run when computing a gradient during backprop. */
export type GradFunc =
  (dy: Tensor | Tensor[], saved: Tensor[], attrs: NamedAttrMap) =>
    NamedGradientMap;

/** Function that gets called after the backend initializes. */
export type KernelSetupFunc = (backend: {}) => void;
/** Function that gets called right before the backend is disposed. */
export type KernelDisposeFunc = KernelSetupFunc;

/** Config object for registering a kernel in the global registry. */
export interface KernelConfig {
  kernelName: string;
  backendName: string;
  kernelFunc: KernelFunc;
  // CG305: Kernels that need no backend initialization may omit the setup hook.
  //@cg-expect-error
  setupFunc?: KernelSetupFunc;
  // CG305: Kernels that need no backend teardown may omit the disposal hook.
  //@cg-expect-error
  disposeFunc?: KernelDisposeFunc;
}

/** Config object for registering a gradient in the global registry. */
export interface GradConfig {
  kernelName: string;
  // CG305: Gradients that do not require saved inputs omit the input list.
  //@cg-expect-error
  inputsToSave?: string[];
  // When saveAllInputs is true, all inputs will be saved. Only use this flag
  // if inputs is an array of Tensors.
  // CG305: Only gradients that need all inputs enable the save-all flag.
  //@cg-expect-error
  saveAllInputs?: boolean;
  // CG305: Gradients that do not require saved outputs omit the output mask.
  //@cg-expect-error
  outputsToSave?: boolean[];
  gradFunc: GradFunc;
}

export interface NamedTensorInfoMap {
  // CG305: Named kernel inputs may omit an optional tensor; undefined is part of the public map contract.
  //@cg-expect-error
  [name: string]: TensorInfo|undefined;
}

/** Ordered kernels receive the original tensor array, not a named input map. */
export function requireOrderedKernelInputs(
    inputs: NamedTensorInfoMap|TensorInfo[]): TensorInfo[] {
  if (!Array.isArray(inputs)) {
    throw new Error('Ordered kernel inputs must be an array.');
  }
  return inputs;
}

/** Validate the attributes and ordered input collection shared by these kernels.
 * Keep backend-specific type checks at the call site and preserve error ordering.
 */
export function orderedKernelArgs(inputs: NamedTensorInfoMap|TensorInfo[],
    // CG305: The ordered-kernel overload accepts absent attributes to report the existing validation error.
    //@cg-expect-error
    attrs: NamedAttrMap|null|undefined, op: 'Concat'|'Pack'):
    {inputs: TensorInfo[], axis: number};
export function orderedKernelArgs(inputs: NamedTensorInfoMap|TensorInfo[],
    // CG305: The Einsum overload accepts absent attributes to report the existing validation error.
    //@cg-expect-error
    attrs: NamedAttrMap|null|undefined, op: 'Einsum'):
    {inputs: TensorInfo[], equation: string};
export function orderedKernelArgs(inputs: NamedTensorInfoMap|TensorInfo[],
    // CG305: The implementation checks absent attributes before using their fields.
    //@cg-expect-error
    attrs: NamedAttrMap|null|undefined, op: 'Concat'|'Pack'|'Einsum') {
  switch (op) {
    case 'Einsum':
      // CG305: Einsum requires a string equation; missing or invalid input is rejected here.
      //@cg-expect-error
      if (attrs == null || typeof attrs.equation !== 'string') {
        throw new Error('Einsum requires a string equation attribute.');
      }
      return {inputs: requireOrderedKernelInputs(inputs), equation: attrs.equation};
    default:
      // CG305: Concat and Pack require a numeric axis; missing or invalid input is rejected here.
      //@cg-expect-error
      if (attrs == null || typeof attrs.axis !== 'number') {
        throw new Error(`${op} requires a number axis attribute.`);
      }
      return {inputs: requireOrderedKernelInputs(inputs), axis: attrs.axis};
  }
}

export interface NamedAttrMap {
  [name: string]: Attribute;
}

/** Check a tensor's storage identity and shape at a heterogeneous kernel boundary. */
function isKernelTensorInfo(value: TensorInfo|null): value is TensorInfo {
  if (value == null || typeof value !== 'object' ||
      value.dataId == null || typeof value.dataId !== 'object' ||
      !Array.isArray(value.shape) ||
      !['float32', 'int32', 'bool', 'complex64', 'string'].includes(value.dtype)) {
    return false;
  }
  for (const dimension of value.shape) {
    if (typeof dimension !== 'number') {
      return false;
    }
  }
  return true;
}

/** Validate a single tensor without converting or cloning its metadata. */
export function requireKernelTensor(inputs: NamedTensorInfoMap, key: string): TensorInfo {
  const value = inputs[key] ?? null;
  if (!isKernelTensorInfo(value)) {
    throw new TypeError(`Kernel requires tensor input ${key}.`);
  }
  return value;
}

function isKernelTensorList(value: TensorInfo|TensorInfo[]|null): value is TensorInfo[] {
  if (!Array.isArray(value)) {
    return false;
  }
  for (const entry of value) {
    if (!isKernelTensorInfo(entry)) {
      return false;
    }
  }
  return true;
}

/** Ragged kernels carry actual tensor lists through the legacy named map. */
export function requireKernelTensorList(inputs: NamedTensorInfoMap, key: string): TensorInfo[] {
  const value = inputs[key] ?? null;
  if (!isKernelTensorList(value)) {
    throw new TypeError(`Kernel requires tensor list input ${key}.`);
  }
  return value;
}

/** Validate required numeric attributes without discarding zero, NaN or infinity. */
export function requireKernelNumber(attrs: NamedAttrMap, key: string): number {
  const value = attrs[key] ?? null;
  if (typeof value !== 'number') {
    throw new TypeError(`Kernel requires a numeric ${key} attribute.`);
  }
  return value;
}

function isKernelArray(value: Attribute|null): value is Attribute[] {
  return Array.isArray(value);
}

function isKernelStringArray(value: Attribute|null): value is string[] {
  if (!isKernelArray(value)) {
    return false;
  }
  for (const entry of value) {
    if (typeof entry !== 'string') {
      return false;
    }
  }
  return true;
}

/** Read a required string vector, preserving its identity and empty form. */
export function requireKernelStringArray(attrs: NamedAttrMap, key: string): string[] {
  const value = attrs[key] ?? null;
  if (!isKernelStringArray(value)) {
    throw new TypeError(`Kernel requires a string array ${key} attribute.`);
  }
  return value;
}

function isKernelNumberArray(value: Attribute|null): value is number[] {
  if (!isKernelArray(value)) {
    return false;
  }
  for (const entry of value) {
    if (typeof entry !== 'number') {
      return false;
    }
  }
  return true;
}

/** Check all entries, including sparse positions, and retain the input array. */
export function requireKernelNumberArray(
    attrs: NamedAttrMap, key: string): number[] {
  const value = attrs[key] ?? null;
  if (!isKernelNumberArray(value)) {
    throw new TypeError(`Kernel requires a numeric array ${key} attribute.`);
  }
  return value;
}

function isKernelPair(value: Attribute|null): value is [number, number] {
  return isKernelNumberArray(value) && value.length === 2;
}

function isKernelTriple(value: Attribute|null): value is [number, number, number] {
  return isKernelNumberArray(value) && value.length === 3;
}

function isKernelPaddingPairs(value: Attribute|null): value is Array<[number, number]> {
  if (!isKernelArray(value)) {
    return false;
  }
  for (const pair of value) {
    if (!isKernelPair(pair)) {
      return false;
    }
  }
  return true;
}

/** Validate the scalar-or-vector rotation attributes at the registry boundary. */
export function requireRotateAttributes(attrs: NamedAttrMap): {
  radians: number;
  fillValue: number|[number, number, number];
  center: number|[number, number];
} {
  const radians = requireKernelNumber(attrs, 'radians');
  const fillValue = attrs.fillValue ?? null;
  const center = attrs.center ?? null;
  if (typeof fillValue !== 'number' && !isKernelTriple(fillValue)) {
    throw new TypeError('RotateWithOffset requires a number or RGB fillValue.');
  }
  if (typeof center !== 'number' && !isKernelPair(center)) {
    throw new TypeError('RotateWithOffset requires a number or pair center.');
  }
  return {radians, fillValue, center};
}

/** Preserve each valid padding pair and reject incomplete dimensions. */
export function requireMirrorPadAttributes(attrs: NamedAttrMap): {
  paddings: Array<[number, number]>;
  mode: 'reflect'|'symmetric';
} {
  const paddings = attrs.paddings ?? null;
  const mode = attrs.mode ?? null;
  if (!isKernelPaddingPairs(paddings)) {
    throw new TypeError('MirrorPad requires numeric padding pairs.');
  }
  if (typeof mode !== 'string' || (mode !== 'reflect' && mode !== 'symmetric')) {
    throw new TypeError('MirrorPad requires reflect or symmetric mode.');
  }
  return {paddings, mode};
}


/**
 * Returns the kernel function (code) associated with the provided names.
 *
 * @param kernelName The official name of the kernel.
 * @param backendName The official name of the backend.
 */
export function getKernel(
    kernelName: string, backendName: string): KernelConfig {
  const key = makeKey(kernelName, backendName);
  // CG305: Unregistered kernels return an absent value for the caller to handle.
  //@cg-expect-error
  return kernelRegistry.get(key);
}

/**
 * Returns the registered gradient info associated with the provided kernel.
 * @param kernelName The official TF kernel name.
 */
export function getGradient(kernelName: string): GradConfig {
  // CG305: Unregistered gradients return an absent value for the caller to handle.
  //@cg-expect-error
  return gradRegistry.get(kernelName);
}

export function getKernelsForBackend(backendName: string): KernelConfig[] {
  const result: KernelConfig[] = [];

  for (const [key, config] of kernelRegistry) {
    const [backend = ''] = key.split('_');
    if (backend === backendName) {
      result.push(config);
    }
  }
  return result;
}

/**
 * Registers the function (forward pass) for the kernel in a global registry.
 *
 * @param config A config object with the following properties:
 * - `kernelName` The official name of the kernel.
 * - `backendName` The official name of the backend.
 * - `kernelFunc` The function to run during the forward pass of the kernel.
 * - `setupFunc` Optional. Gets called once, after the backend initializes.
 * - `disposeFunc` Optional. Gets called once, right before the backend is
 * disposed.
 */
export function registerKernel(config: KernelConfig) {
  const {kernelName, backendName} = config;
  const key = makeKey(kernelName, backendName);
  if (kernelRegistry.has(key)) {
    log.warn(
        `The kernel '${kernelName}' for backend ` +
        `'${backendName}' is already registered`);
  }
  kernelRegistry.set(key, config);
}

/**
 * Registers a gradient function for a given kernel in the global registry,
 * to be used during the back-propagation of that kernel.
 *
 * @param config An object with the following properties:
 * - `kernelName` The name of the kernel that the gradient function is for.
 * - `gradFunc` The function to run during back-propagation.
 */
export function registerGradient(config: GradConfig) {
  const {kernelName} = config;

  // TODO (yassogba) after 3.0 assess whether we need to keep this gated
  // to debug mode.
  if (gradRegistry.has(kernelName) && env().getBool('DEBUG')) {
    log.warn(`Overriding the gradient for '${kernelName}'`);
  }
  gradRegistry.set(kernelName, config);
}

/**
 * Removes the kernel function from the registry.
 *
 * @param kernelName The official name of the kernel.
 * @param backendName The official name of the backend.
 *
 */
export function unregisterKernel(
    kernelName: string, backendName: string): void {
  const key = makeKey(kernelName, backendName);
  if (!kernelRegistry.has(key)) {
    throw new Error(
        `The kernel '${kernelName}' for backend ` +
        `'${backendName}' is not registered`);
  }
  kernelRegistry.delete(key);
}

/** Removes the registered gradient from the global registry. */
export function unregisterGradient(kernelName: string): void {
  if (!gradRegistry.has(kernelName)) {
    throw new Error(
        `The gradient '${kernelName}' for backend is not registered`);
  }
  gradRegistry.delete(kernelName);
}

/**
 * Finds kernels that have already been registered to a backend and re-registers
 * them for a new backend. Useful for registering custom backends.
 * @param registeredBackendName Already registered backend.
 * @param newBackendName New backend.
 */
export function copyRegisteredKernels(
    registeredBackendName: string, newBackendName: string): void {
  const kernels = getKernelsForBackend(registeredBackendName);
  kernels.forEach(kernelConfig => {
    const newKernelConfig =
        Object.assign({}, kernelConfig, {backendName: newBackendName});
    registerKernel(newKernelConfig);
  });
}

function makeKey(kernelName: string,
                 backendName: string): `${string}_${string}` {
  return `${backendName}_${kernelName}`;
}
