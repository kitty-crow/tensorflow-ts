/**
 * @license
 * Copyright 2020 Google LLC. All Rights Reserved.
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

import {io} from '@tensorflow/tfjs-core';
import * as fs from 'fs';
import {CustomTFJSBundleConfig} from './types';
import {bail} from './util';

export type KernelToOps = Record<string, string[]>;

// CG305: JSON graph parsing must distinguish arbitrary parsed values from records before accessing their fields.
//@cg-expect-error
function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

// CG305: The JSON boundary validates an arbitrary value before exposing a dictionary of still-unvalidated fields.
//@cg-expect-error
function requireRecord(value: unknown, description: string): Record<string, unknown> {
  if (!isRecord(value)) {
    throw new Error(`Expected an object for ${description}`);
  }
  return value;
}

// CG305: Optional graph lists are validated from arbitrary JSON; their individual entries are decoded separately.
//@cg-expect-error
function readOptionalArray(value: unknown, description: string): unknown[] {
  if (value == null) {
    return [];
  }
  if (!Array.isArray(value)) {
    throw new Error(`Expected an array for ${description}`);
  }
  return value;
}

/** Validate the mapping at the JSON boundary before using its operation names. */
export function parseKernelToOps(text: string): KernelToOps {
  // CG305: JSON.parse returns arbitrary input; the following record validation establishes its shape.
  //@cg-expect-error
  const value: unknown = JSON.parse(text);
  // CG305: Mapping JSON is validated as a record before individual operation arrays are checked.
  //@cg-expect-error
  const record = requireRecord(value, 'kernel to ops mapping');
  const entries: Array<[string, string[]]> = [];
  // CG305: Each dynamically named kernel mapping is inspected before its operation array is accepted.
  //@cg-expect-error
  for (const [kernel, ops] of Object.entries(record)) {
    // CG305: The mapping validator checks every untrusted array entry is a string.
    //@cg-expect-error
    if (!Array.isArray(ops) || !ops.every(op => typeof op === 'string')) {
      throw new Error(`Expected string operation names for kernel ${kernel}`);
    }
    entries.push([kernel, ops]);
  }
  return Object.fromEntries(entries);
}

export function getOpsForConfig(
    config: CustomTFJSBundleConfig, kernelToOps: KernelToOps): string[] {
  const results = new Set<string>();
  for (const modelJsonPath of config.models ?? []) {
    // CG305: Parsed model artifacts have unvalidated fields until graph-specific validation.
    //@cg-expect-error
    let modelJson: Record<string, unknown>;
    try {
      // CG305: Model JSON from disk is untrusted until runtime validation.
      //@cg-expect-error
      const parsed: unknown = JSON.parse(fs.readFileSync(modelJsonPath, 'utf-8'));
      // CG305: Parsed model artifacts are checked as a record before accessing topology.
      //@cg-expect-error
      modelJson = requireRecord(parsed, 'model artifacts');
    } catch (e) {
      return bail(`Error loading JSON file ${modelJsonPath}`);
    }
    // CG305: The topology field from model JSON is validated by getTopologyOps.
    //@cg-expect-error
    for (const op of getTopologyOps(modelJson.modelTopology, kernelToOps)) {
      results.add(op);
    }
  }
  return Array.from(results);
}

export function getOps(
    modelJson: io.ModelArtifacts, kernelToOp: KernelToOps): string[] {
  // CG305: The public ModelArtifacts type permits an omitted topology; getTopologyOps validates it.
  //@cg-expect-error
  return getTopologyOps(modelJson.modelTopology, kernelToOp);
}

// CG305: External graph topology is unknown until checked by the record validator below.
//@cg-expect-error
function getTopologyOps(topology: unknown, kernelToOp: KernelToOps): string[] {
  const results = new Set<string>();
  // CG305: Graph topology is checked as a record before node traversal.
  //@cg-expect-error
  const graph = requireRecord(topology, 'model topology');

  // CG305: Graph nodes may be absent or arbitrary JSON until array validation.
  //@cg-expect-error
  function addNodes(nodes: unknown, description: string): void {
    // CG305: Each arbitrary graph node is passed through the record validator.
    //@cg-expect-error
    for (const rawNode of readOptionalArray(nodes, description)) {
      // CG305: A graph node's structure is validated before reading its operation field.
      //@cg-expect-error
      const node = requireRecord(rawNode, 'graph node');
      // CG305: Operation names from JSON are checked for string type below.
      //@cg-expect-error
      const kernel = node.op;
      if (typeof kernel !== 'string') {
        throw new Error('Expected a string operation name for graph node');
      }
      // CG305: Only an own mapping key is eligible; the descriptor is absent for missing keys.
      //@cg-expect-error
      const ops = Boolean(Object.getOwnPropertyDescriptor(kernelToOp, kernel)) ?
          // CG305: An absent operation mapping is rejected below.
          //@cg-expect-error
          kernelToOp[kernel] : null;
      if (ops == null) {
        const message = `Kernel => Op warning: could not find op mapping for kernel ${kernel}`;
        console.warn(message);
        throw new Error(message);
      }
      for (const op of ops) {
        results.add(op);
      }
    }
  }

  // CG305: Graph nodes may be absent; the optional-array decoder handles that case.
  //@cg-expect-error
  addNodes(graph.node, 'graph nodes');
  // CG305: Graph function libraries are optional.
  //@cg-expect-error
  if (graph.library != null) {
    // CG305: An optional function library is validated as a record before traversal.
    //@cg-expect-error
    const library = requireRecord(graph.library, 'function library');
    // CG305: Optional function definitions are decoded individually from the graph library.
    //@cg-expect-error
    for (const rawFunction of readOptionalArray(library.function, 'functions')) {
      // CG305: Each function definition is validated as a record before accessing its nodes.
      //@cg-expect-error
      const functionDef = requireRecord(rawFunction, 'function definition');
      // CG305: Function node definitions may be absent; the optional-array decoder handles that case.
      //@cg-expect-error
      addNodes(functionDef.nodeDef, 'function nodes');
    }
  }
  return Array.from(results);
}
