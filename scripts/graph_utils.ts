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

function isStringArray(value: unknown): value is string[] {
  return Array.isArray(value) && value.every(item => typeof item === 'string');
}

/** Decode the dependency graph without trusting the JSON parser's result. */
export function parseDependencyGraph(text: string): Graph<string[]> {
  const parsed: unknown = JSON.parse(text);
  if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error('Dependency graph must be an object');
  }
  const entries: [string, unknown][] = Object.entries(parsed);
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

export type Graph<V extends Iterable<string> = Iterable<string>> = {
  [node: string]: V
}

/**
 * Verify that an object is a valid graph.
 */
export function verifyGraph(graph: Graph) {
  const nodes = new Set(Object.keys(graph));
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
function snapshotGraph(graph: Graph): Graph<string[]> {
  return Object.fromEntries(Object.entries(graph).map(
      ([node, edges]): [string, string[]] => [node, Array.from(edges)]));
}

/**
 * Transpose a directed graph i.e. reverse the direction of the edges.
 */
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
    node: string, graph: Graph, subnodes = new Set<string>()): Set<string> {
  const directSubnodes = Boolean(Object.getOwnPropertyDescriptor(graph, node)) ?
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
export function findDeps(packages: Iterable<string>): Set<string> {
  return findAllSubgraphs(packages, DEPENDENCY_GRAPH);
}

/**
 * Find the reverse dependencies of the given packages, i.e. find the
 * set of packages that include at least one of the given packages in
 * their transitive closure of dependencies.
 */
export function findReverseDeps(packages: Iterable<string>): Set<string> {
  return findAllSubgraphs(packages, REVERSE_DEPENDENCY_GRAPH);
}
