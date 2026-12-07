/**
 * @license
 * Copyright 2018 Google LLC
 *
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 * =============================================================================
 */

/**
 * Executor: Evaluates SymbolicTensor based on feeds.
 */

import {cast, dispose, memory, Tensor, util} from '@tensorflow/tfjs-core';

import {ValueError} from '../errors';
import {Kwargs} from '../types';
import {LruCache} from '../utils/executor_utils';
import {requiredElement, requiredEntry, toList} from '../utils/generic_utils';

import {InputLayer} from './input_layer';
import {SymbolicTensor} from './topology';

/**
 * Helper function to check the dtype and shape compatibility of a feed value.
 */
function assertFeedCompatibility(key: SymbolicTensor, val: Tensor): Tensor {
  // Check dtype compatibility.
  if (key.dtype == null || key.dtype === val.dtype) {
    //  a.  If types match, return val tensor as is.
    return val;
  }
  try {
    //  b. Attempt to convert to expected type.
    return cast(val, key.dtype);
  } catch (err) {
    //  c. If conversion fails, return helpful error.
    throw new ValueError(
        `The dtype of the feed (${val.dtype}) can not be cast to the dtype ` +
        `of the key '${key.name}' (${key.dtype}).`);
  }
}

/**
 * A concrete Tensor value for a symbolic tensor as the key.
 */
export interface Feed {
  key: SymbolicTensor;
  value: Tensor;
}

/**
 * FeedDict: A mapping from unique SymbolicTensors to feed values for them.
 * A feed value is a concrete value represented as an `Tensor`.
 */
export class FeedDict {
  private id2Value: {[id: number]: Tensor} = {};
  private id2Mask: {[id: number]: Tensor} = {};
  private name2Id: {[name: string]: number} = {};

  /**
   * Constructor, optionally does copy-construction.
   * @param feeds An Array of `Feed`s, or another `FeedDict`, in which case
   *   copy-construction will be performed.
   */
  // CG305: An empty feed dictionary can be constructed without feeds.
  //@cg-expect-error
  constructor(feeds?: Feed[]|FeedDict) {
    if (feeds instanceof FeedDict) {
      this.id2Value = {...feeds.id2Value};
      this.id2Mask = {...feeds.id2Mask};
      this.name2Id = {...feeds.name2Id};
      return;
    }
    if (feeds == null) {
      return;
    }
    for (const feed of feeds) {
      this.add(feed.key, feed.value);
    }
  }

  /** Map a feed name to its existing tensor ID, retaining its original error. */
  private namedFeedId(name: string): number {
    const id = util.requiredProperty(this.name2Id, name,
        () => new ValueError(`Feed dict has no SymbolicTensor name: ${name}`));
    return id;
  }

  /**
   * Add a key-value pair to the FeedDict.
   *
   * @param key The key of the feed.
   * @param value The value of the tensor feed.
   * @param mask The value of the mask feed (optional).
   * @returns This `FeedDict`.
   * @throws ValueError: If the key `SymbolicTensor` already exists in the
   *   `FeedDict`.
   */
  // CG305: A feed can carry no mask.
  //@cg-expect-error
  add(key: SymbolicTensor, value: Tensor, mask?: Tensor): FeedDict {
    // CG305: Feed insertion checks existing entries before adding a new value.
    //@cg-expect-error
    if (!(this.id2Value[key.id] == null)) {
      throw new ValueError(`Duplicate key: name=${key.name}, id=${key.id}`);
    }
    {
      this.id2Value[key.id] = assertFeedCompatibility(key, value);
      this.name2Id[key.name] = key.id;
      if (mask != null) {
        this.id2Mask[key.id] = mask;
      }
    }
    return this;
  }

  /**
   * Add a Feed to the FeedDict.
   * @param feed The new `Feed` to add.
   * @returns This `FeedDict`.
   */
  addFeed(feed: Feed) {
    this.add(feed.key, feed.value);
  }

  /**
   * Probe whether a key already exists in the FeedDict.
   * @param key
   */
  hasKey(key: SymbolicTensor): boolean {
    // CG305: Membership checking must return false for an absent feed.
    //@cg-expect-error
    return this.id2Value[key.id] != null;
  }

  /**
   * Get all the SymbolicTensor available in this FeedDict.
   */
  names(): string[] {
    return Object.keys(this.name2Id);
  }

  /**
   * Get the feed value for given key.
   * @param key The SymbolicTensor, or its name (as a string), of which the
   *     value is sought.
   * @returns If `key` exists, the corresponding feed value.
   * @throws ValueError: If `key` does not exist in this `FeedDict`.
   */
  getValue(key: SymbolicTensor|string): Tensor {
    const id = typeof key === 'string' ? this.namedFeedId(key) : key.id;
    const value = util.requiredProperty(this.id2Value, id,
        () => new ValueError(`Nonexistent key: ${typeof key === 'string' ? key : key.name}`));
    return value;
  }

  /**
   * Get the feed mask for given key.
   * @param key The SymbolicTensor, or its name (as a string), of which the
   *     value is sought.
   * @returns If `key` exists, the corresponding feed mask.
   * @throws ValueError: If `key` does not exist in this `FeedDict`.
   */
  getMask(key: SymbolicTensor|string): Tensor {
    if (typeof key === 'string') {
      // CG305: A named feed may have no mask; the lookup preserves that absence.
      //@cg-expect-error
      return this.id2Mask[this.namedFeedId(key)];
    }
    // CG305: A nonexistent symbolic feed triggers the existing ValueError.
    //@cg-expect-error
    if (this.id2Value[key.id] == null) {
      throw new ValueError(`Nonexistent key: ${key.name}`);
    }
    // CG305: A valid feed can have no associated mask.
    //@cg-expect-error
    return this.id2Mask[key.id];
  }

  /** Dispose all mask Tensors held by this object. */
  disposeMasks() {
    if (this.id2Mask != null) {
      dispose(this.id2Mask);
    }
  }
}

// Cache for topologically sorted SymbolicTensors for given execution
// targets (i.e., fetches).
export const cachedSorted: LruCache<SymbolicTensor[]> =
    new LruCache<SymbolicTensor[]>();

// Cache for recipient count maps for given execution targets (i.e., fetches).
export const cachedRecipientCounts: LruCache<RecipientCounts> =
    new LruCache<RecipientCounts>();

export function updateCacheMaxEntries(maxEntries: number) {
  if (cachedSorted != null) {
    cachedSorted.setMaxEntries(maxEntries);
  }
  if (cachedRecipientCounts != null) {
    cachedRecipientCounts.setMaxEntries(maxEntries);
  }
}

/**
 * Interface for the optional object used for probing the memory
 * usage and other statistics during execution.
 */
export interface ExecutionProbe {
  /**
   * Maximum number of tensors that exist during all steps of the
   * execution. Tensor counts are measured at the beginning of every
   * step.
   */
  // CG305: Memory probes can omit a maximum initial value.
  //@cg-expect-error
  maxNumTensors?: number;

  /**
   * Minimum number of tensors that exist during all steps of the
   * execution. Tensor counts are measured at the beginning of every
   * step.
   */
  // CG305: Memory probes can omit a minimum initial value.
  //@cg-expect-error
  minNumTensors?: number;
}

/**
 * Execute a SymbolicTensor by using concrete feed values.
 *
 * A `SymbolicTensor` object is a node in a computation graph of TF.js
 * Layers. The object is backed by a source layer and input
 * `SymbolicTensor`s to the source layer. This method evaluates
 * the `call()` method of the source layer, using concrete values of the
 * inputs obtained from either
 * * `feedDict`, if the input key exists in `feedDict`, or else,
 * * a recursive call to `execute()` itself.
 *
 * @param x: The `SymbolicTensor` to execute.
 * @param feedDict: The feed values, as base condition of the recursion.
 *   execution.
 * @param kwargs: Optional keyword arguments.
 * @param probe: A probe object (of interface `ExecutionProbe`) used for
 *   testing memory footprint of `execute` calls.
 * @returns Result of the execution.
 * @throws ValueError: If any `SymbolicTensor`s from `InputLayer`s
 *   encountered during the execution lacks a feed value in `feedDict`.
 */
export function execute(
    fetches: SymbolicTensor|SymbolicTensor[], feedDict: FeedDict,
    // CG305: Execution accepts omitted kwargs and optional memory probe.
    //@cg-expect-error
    kwargs?: Kwargs, probe?: ExecutionProbe): Tensor|
    Tensor[]|[Tensor | Tensor[]] {
  // CG305: The execution training flag is read from optional kwargs; omitted training is falsy.
  //@cg-expect-error
  const training: boolean = kwargs == null ? false : kwargs['training'];

  const arrayFetches = Array.isArray(fetches);
  const fetchArray: SymbolicTensor[] =
      arrayFetches ? fetches : [fetches];

  const outputNames = fetchArray.map(t => t.name);
  const finalOutputs: Tensor[] = [];
  const feedNames = feedDict.names();
  for (const outputName of outputNames) {
    if (feedNames.indexOf(outputName) !== -1) {
      finalOutputs.push(feedDict.getValue(outputName));
    } else {
      finalOutputs.push(null);
    }
  }

  if (probe != null) {
    // For optional probing of memory footprint during execution.
    probe.maxNumTensors = -Infinity;
    probe.minNumTensors = Infinity;
  }

  // Check cache.
  const fetchAndFeedKey =
      outputNames.join(',') + '|' + feedDict.names().sort().join(',');
  let sorted: SymbolicTensor[]|null = cachedSorted.get(fetchAndFeedKey) ?? null;
  let recipientCounts: {[fetchName: string]: number};
  if (sorted == null) {
    // Cache doesn't contain the desired combination of fetches. Compute
    // topological sort for the combination for the first time.
    const out = sortAndCountRecipients(fetchArray, feedDict);
    sorted = out.sorted;
    recipientCounts = out.recipientCounts;

    // Store results in cache for future use.
    cachedSorted.put(fetchAndFeedKey, sorted);
    cachedRecipientCounts.put(fetchAndFeedKey, recipientCounts);
  }
  recipientCounts = {};
  if (!training) {
    Object.assign(recipientCounts, cachedRecipientCounts.get(fetchAndFeedKey) ?? {});
  }

  const internalFeedDict = new FeedDict(feedDict);

  // Start iterative execution on the topologically-sorted SymbolicTensors.
  for (let i = 0; i < sorted.length; ++i) {
    if (probe != null) {
      // For optional probing of memory usage during execution.
      const numTensors = memory().numTensors;
      // CG305: A caller-owned probe can be mutated between layer calls; read both fields before either write.
      //@cg-expect-error
      const {maxNumTensors, minNumTensors} = probe;
      // CG305: If a callback removes the maximum, preserve the original comparison and write of the absent value.
      //@cg-expect-error
      probe.maxNumTensors = numTensors > maxNumTensors ?
          numTensors : maxNumTensors;
      // CG305: If a callback removes the minimum, preserve the original comparison and write of the absent value.
      //@cg-expect-error
      probe.minNumTensors = numTensors < minNumTensors ?
          numTensors : minNumTensors;
    }

    const symbolic = requiredElement(sorted, i);
    const srcLayer = symbolic.sourceLayer;
    if (srcLayer instanceof InputLayer) {
      continue;
    }
    const inputValues: Tensor[] = [];
    const inputMasks: Tensor[] = [];
    const tensorsToDispose: Tensor[] = [];

    let maskExists = false;
    for (const input of symbolic.inputs) {
      const value = internalFeedDict.getValue(input);
      const mask = internalFeedDict.getMask(input);
      inputValues.push(value);
      inputMasks.push(mask);
      if (mask != null) {
        maskExists = true;
      }
      if (training) continue;
      const remaining = requiredEntry(recipientCounts, input.name) - 1;
      recipientCounts[input.name] = remaining;
      if (remaining === 0 && !feedDict.hasKey(input) &&
          outputNames.indexOf(input.name) === -1 && !value.isDisposed &&
          input.sourceLayer.stateful !== true) {
        tensorsToDispose.push(value);
      }
    }

    if (maskExists) {
      kwargs = kwargs || {};
      // CG305: The first input may be unmasked even if a subsequent input has a mask.
      //@cg-expect-error
      kwargs['mask'] = inputMasks[0];
    }
    const outputTensors =
        toList(srcLayer.apply(inputValues, kwargs)) as Tensor[];
    let outputMask: Tensor|Tensor[] = null;
    if (srcLayer.supportsMasking) {
      outputMask = srcLayer.computeMask(inputValues, inputMasks);
    }
    const layerOutputs = getNodeOutputs(symbolic);
    const outputSymbolicTensors =
        Array.isArray(layerOutputs) ? layerOutputs : [layerOutputs];
    for (let i = 0; i < outputSymbolicTensors.length; ++i) {
      if (!internalFeedDict.hasKey(requiredElement(outputSymbolicTensors, i))) {
        internalFeedDict.add(
            requiredElement(outputSymbolicTensors, i), requiredElement(outputTensors, i),
            // CG305: A layer may return no mask or an empty output mask list.
            //@cg-expect-error
            Array.isArray(outputMask) ? outputMask[0] : outputMask);
      }
      const index = outputNames.indexOf(requiredElement(outputSymbolicTensors, i).name);
      if (index !== -1) {
        finalOutputs[index] = requiredElement(outputTensors, i);
      }
    }

    if (!training) {
      // Clean up Tensors that are no longer needed.
      dispose(tensorsToDispose);
    }
  }
  // NOTE(cais): Unlike intermediate tensors, we don't discard mask
  // tensors as we go, because these tensors are sometimes passed over a
  // series of mutliple layers, i.e., not obeying the immediate input
  // relations in the graph. If this becomes a memory-usage concern,
  // we can improve this in the future.
  internalFeedDict.disposeMasks();

  return arrayFetches ? finalOutputs : requiredElement(finalOutputs, 0);
}

type RecipientCounts = {
  [fetchName: string]: number
};

export type RecipientMap = {
  [fetchName: string]: Set<string>;
};

/**
 * Sort the `SymbolicTensor`s topologically, for an array of fetches.
 *
 * This function calls analyzeFetchGraph and
 * merges their results.
 *
 * @param fetch The array of fetches requested. Must be a non-empty array.
 * @param feedDict The dictionary of fed values.
 * @returns sorted: Topologically-sorted array of SymbolicTensors.
 *   recipientCounts: Recipient counts for all SymbolicTensors in `sorted`.
 */
function sortAndCountRecipients(
    fetches: SymbolicTensor[], feedDict: FeedDict):
    {sorted: SymbolicTensor[], recipientCounts: RecipientCounts} {
  util.assert(
      fetches != null && fetches.length > 0,
      () => `Expected at least one fetch, got none`);

  const finalSorted: SymbolicTensor[] = [];
  const finalRecipientMap: RecipientMap = {};
  if (fetches.length === 1) {
    // Special-case a single fetch for efficiency.
    const out =
        analyzeFetchGraph(requiredElement(fetches, 0), feedDict);
    return {sorted: out.sorted, recipientCounts: recipientMap2Counts(out.recipientMap)};
  }
  const visited = new Set<string>();
  for (const fetch of fetches) {
    const {sorted, recipientMap} =
        analyzeFetchGraph(fetch, feedDict);

    // Merge sorted SymbolicTensor Arrays.
    for (const symbolicTensor of sorted) {
      if (!visited.has(symbolicTensor.name)) {
        finalSorted.push(symbolicTensor);
        visited.add(symbolicTensor.name);
      }
    }

    // Merge recipient maps.
    for (const name in recipientMap) {
      const recipients = finalRecipientMap[name] ?? new Set<string>();
      finalRecipientMap[name] = recipients;
      requiredEntry(recipientMap, name).forEach(recipient => recipients.add(recipient));
    }
  }
  return {
    sorted: finalSorted,
    recipientCounts: recipientMap2Counts(finalRecipientMap)
  };
}

function recipientMap2Counts(recipientMap: RecipientMap): RecipientCounts {
  const recipientCounts: RecipientCounts = {};
  for (const name in recipientMap) {
    recipientCounts[name] = requiredEntry(recipientMap, name).size;
  }
  return recipientCounts;
}

/**
 * Sort the `SymbolicTensor`s topologically, for a single fetch.
 *
 * This helper function processes the upstream SymbolicTensors of a single
 * fetch.
 *
 * @param fetch The single fetch requested.
 * @param feedDict The dictionary of fed values.
 * @returns sorted: Topologically-sorted array of SymbolicTensors.
 *   recipientMap: Recipient names for all SymbolicTensors in `sorted`.
 */
export function analyzeFetchGraph(
    fetch: SymbolicTensor, feedDict: FeedDict):
    {sorted: SymbolicTensor[], recipientMap: RecipientMap} {
  const visited = new Set<string>();
  const sorted: SymbolicTensor[] = [];
  const recipientMap: RecipientMap = {};

  // Put keys of the feedDict into visited first, so they don't have to be
  // walked. This is needed in case where there are feeds for intermediate
  // SymbolicTensors of the graph.
  for (const key of feedDict.names()) {
    visited.add(key);
  }

  const stack: SymbolicTensor[] = [];
  const marks: number[] = [];

  // Initial population of stack and marks.
  stack.push(fetch);

  while (stack.length > 0) {
    const top = requiredElement(stack, stack.length - 1);
    if (visited.has(top.name)) {
      stack.pop();
      continue;
    }
    const topIsMarked = marks.length > 0 &&
        requiredElement(marks, marks.length - 1) === stack.length - 1;
    if (top.inputs.length === 0 || topIsMarked) {
      // Input SymbolicTensor or all children have been visited.
      stack.pop();
      sorted.push(top);
      visited.add(top.name);
      removeVisitedMark(marks, topIsMarked);
      continue;
    }
    // A non-input SymbolicTensor whose upstream tensors have not been visited.
    marks.push(stack.length - 1);
    for (const input of top.inputs) {
      // Count recipients regardless of whether the input has been visited.
      const recipients = recipientMap[input.name] ?? new Set<string>();
      recipientMap[input.name] = recipients;
      recipients.add(top.name);
      if (visited.has(input.name)) {
        continue;
      }
      stack.push(input);
    }
  }
  return {sorted, recipientMap};
}

/**
 * Get the symbolic output tensors of the node to which a given fetch belongs.
 * @param fetch The fetched symbolic tensor.
 * @returns The Array of symbolic tensors output by the node to which `fetch`
 *   belongs.
 */
function getNodeOutputs(fetch: SymbolicTensor): SymbolicTensor|
    SymbolicTensor[] {
  if (fetch.sourceLayer.inboundNodes.length === 1) {
    return fetch.sourceLayer.output;
  }
  let nodeIndex: number = null;
  for (let i = 0; i < fetch.sourceLayer.inboundNodes.length; ++i) {
    const outputs = requiredElement(fetch.sourceLayer.inboundNodes, i).outputTensors;
    if (outputs.some(outputTensor => outputTensor.id === fetch.id)) {
      nodeIndex = i;
    }
  }
  return fetch.sourceLayer.getOutputAt(nodeIndex);
}

function removeVisitedMark(marks: number[], topIsMarked: boolean): void {
  if (topIsMarked) {
    marks.pop();
  }
}
