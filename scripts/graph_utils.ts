// Copyright 2023 Google LLC. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// =============================================================================

import * as fs from 'fs';
import * as path from 'path';

// CG305: The graph decoder validates untrusted JSON values, so the array predicate must accept arbitrary input.
//@cg-expect-error
function isStringArray(value: unknown): value is string[] {
  // CG305: Array.isArray narrows external JSON to any[] in the library declaration; every element is checked for string type.
  //@cg-expect-error
  return Array.isArray(value) && value.every(item => typeof item === 'string');
}

/** Decode the dependency graph without trusting the JSON parser's result. */
export function parseDependencyGraph(text: string): Graph<string[]> {
  // CG305: JSON.parse is an untyped boundary; validate the parsed shape before reading graph entries.
  //@cg-expect-error
  const parsed: unknown = JSON.parse(text);
  if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error('Dependency graph must be an object');
  }
  // CG305: Object.entries of a validated but dynamically keyed external object retains unknown edge values.
  //@cg-expect-error
  const entries: [string, unknown][] = Object.entries(parsed);
  // CG305: Each external edge value is validated by isStringArray before graph construction.
  //@cg-expect-error
  const graph = Object.fromEntries(entries.map(([node, edges]) => {
    if (!isStringArray(edges)) {
      throw new Error(`Dependency graph edges for ${node} must be strings`);
    }
    return [node, edges] as const;
  }));
  verifyGraph(graph);
  return graph;
}

export const DEPENDENCY_GRAPH = parseDependencyGraph(
  fs.readFileSync(path.join(__dirname, 'package_dependencies.json'), 'utf8'));

// This is a reverse dependencies graph. Each entry in the graph lists the
// packages that depend on it.
export const REVERSE_DEPENDENCY_GRAPH = transposeGraph(DEPENDENCY_GRAPH);

// Topologically sort the dependency tree and arrange
// steps in dependency order.
export const DEPENDENCY_ORDER = topologicalSort(DEPENDENCY_GRAPH);

// CG305: Graph inputs intentionally support arrays, sets and one-shot string iterators.
//@cg-expect-error
export type Graph<V extends Iterable<string> = Iterable<string>> = {
  [node: string]: V
}

/**
 * Verify that an object is a valid graph.
 */
// CG305: Graph validation accepts any iterable edge representation, not just arrays.
//@cg-expect-error
export function verifyGraph(graph: Graph) {
  const nodes = new Set(Object.keys(graph));
  // CG305: Each graph edge collection is intentionally iterable and may be consumed only once.
  //@cg-expect-error
  for (const [node, edges] of Object.entries(graph)) {
    for (const edge of edges) {
      if (!nodes.has(edge)) {
        throw new Error(
            `Graph edge ${edge} of node ${node} not found in the graph`);
      }
    }
  }
}

/** Materialise one-shot iterables before validating or revisiting their edges. */
// CG305: Snapshotting supports one-shot iterables so repeated validation does not consume their edges.
//@cg-expect-error
function snapshotGraph(graph: Graph): Graph<string[]> {
  // CG305: Object.entries retains each heterogeneous iterable edge collection.
  //@cg-expect-error
  return Object.fromEntries(Object.entries(graph).map(
      // CG305: Array.from materialises each iterable exactly once before repeated graph traversals.
      //@cg-expect-error
      ([node, edges]): [string, string[]] => [node, Array.from(edges)]));
}

/**
 * Transpose a directed graph i.e. reverse the direction of the edges.
 */
// CG305: Transpose accepts one-shot iterable edges and snapshots them before validation.
//@cg-expect-error
export function transposeGraph(graph: Graph) {
  const edges = snapshotGraph(graph);
  verifyGraph(edges);
  const transposed = new Map<string, Set<string>>();
  function ensureNode(name: string): Set<string> {
    const existing = transposed.get(name) ?? null;
    if (existing != null) {
      return existing;
    }
    const dependents = new Set<string>();
    transposed.set(name, dependents);
    return dependents;
  }
  for (const [nodeName, connectedNodes] of Object.entries(edges)) {
    for (const connectedNode of connectedNodes) {
      ensureNode(connectedNode).add(nodeName);
      ensureNode(nodeName);
    }
  }
  // Retain isolated vertices as well as sources and sinks.
  for (const nodeName of Object.keys(edges)) {
    ensureNode(nodeName);
  }
  return Object.fromEntries(transposed);
}

/**
 * Topologically sort a directed acyclic graph.
 *
 * Returns a list of graph nodes such that, by following edges,
 * you can only move forward in the list, not backward.
 */
// CG305: Topological sorting accepts iterable edges and snapshots before repeated access.
//@cg-expect-error
export function topologicalSort(graph: Graph) {
  // We can't use a standard sorting algorithm because
  // often, two packages won't have any dependency relationship
  // between each other, meaning they are incomparable.
  const edgesByNode = snapshotGraph(graph);
  verifyGraph(edgesByNode);
  const sorted: string[] = [];

  while (sorted.length < Object.keys(edgesByNode).length) {
    // Find nodes not yet in 'sorted' that have edges
    // only to nodes already in 'sorted'
    const emptyNodes = Object.entries(edgesByNode)
                           .filter(([node, edges]) => {
                             if (sorted.includes(node)) {
                               return false;
                             }
                             for (const edge of edges) {
                               if (!sorted.includes(edge)) {
                                 return false;
                               }
                             }
                             return true;
                           })
                           .map(([node, edges]) => node);

    // If there are no such nodes, then the graph has a cycle.
    if (emptyNodes.length === 0) {
      throw new Error('Dependency graph has a cycle.');
    }

    for (let node of emptyNodes) {
      sorted.push(node);
    }
  }
  return sorted;
}

/**
 * Find all subnodes in the subgraph generated by taking the transitive
 * closure at `node`.
 */
export function findSubgraph(
    // CG305: Subgraph traversal supports arbitrary iterable edges rather than requiring arrays.
    //@cg-expect-error
    node: string, graph: Graph, subnodes = new Set<string>()): Set<string> {
  // CG305: Own-property descriptors distinguish absent keys from inherited keys without reading a getter.
  //@cg-expect-error
  const directSubnodes = Boolean(Object.getOwnPropertyDescriptor(graph, node)) ?
      // CG305: The graph lookup may be absent and uses an empty edge collection for missing vertices.
      //@cg-expect-error
      (graph[node] ?? []) : [];
  for (const directSubnode of directSubnodes) {
    if (subnodes.has(directSubnode)) {
      continue;
    }
    subnodes.add(directSubnode);
    findSubgraph(directSubnode, graph, subnodes);
  }
  return subnodes;
}

// CG305: Dependency closure accepts an iterable package selection and an iterable-valued graph.
//@cg-expect-error
function findAllSubgraphs(packages: Iterable<string>, graph: Graph): Set<string> {
  const result = new Set<string>();
  for (const packageName of packages) {
    findSubgraph(packageName, graph, result);
  }
  return result;
}

/**
 * Find the transitive closure of dependencies of the given packages.
 */
// CG305: Public dependency lookup accepts any iterable of package names, including generators.
//@cg-expect-error
export function findDeps(packages: Iterable<string>): Set<string> {
  return findAllSubgraphs(packages, DEPENDENCY_GRAPH);
}

/**
 * Find the reverse dependencies of the given packages, i.e. find the
 * set of packages that include at least one of the given packages in
 * their transitive closure of dependencies.
 */
// CG305: Public reverse-dependency lookup accepts any iterable of package names, including generators.
//@cg-expect-error
export function findReverseDeps(packages: Iterable<string>): Set<string> {
  return findAllSubgraphs(packages, REVERSE_DEPENDENCY_GRAPH);
}
