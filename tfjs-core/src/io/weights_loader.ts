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

import {env} from '../environment';

import {NamedTensorMap} from '../tensor_types';
import * as util from '../util';
import {requiredKernelEntry} from '../ops/shape_dimension';
import {CompositeArrayBuffer} from './composite_array_buffer';
import {decodeWeights} from './io_utils';
import {monitorPromisesProgress} from './progress';
import {requiredWeightByteSize, LoadOptions, WeightsManifestConfig, WeightsManifestEntry} from './types';

/**
 * Reads binary weights data from a number of URLs.
 *
 * @param fetchURLs URLs to send the HTTP requests at, using `fetch` calls.
 * @param requestOptions RequestInit (options) for the HTTP requests.
 * @param fetchFunc Optional overriding value for the `window.fetch` function.
 * @param onProgress Optional, progress callback function, fired periodically
 *   before the load is completed.
 * @returns A `Promise` of an Array of `ArrayBuffer`. The Array has the same
 *   length as `fetchURLs`.
 */
export async function loadWeightsAsArrayBuffer(
  // CG305: Weight loading accepts omitted load options.
  //@cg-expect-error
  fetchURLs: string[], loadOptions?: LoadOptions): Promise<ArrayBuffer[]> {
  if (loadOptions == null) {
    loadOptions = {};
  }

  // CG305: Weight loading can use the platform fetch function when no override is supplied.
  //@cg-expect-error
  const fetchFunc = loadOptions.fetchFunc == null ? env().platform.fetch :
    loadOptions.fetchFunc;

  // Create the requests for all of the weights in parallel.
  const requests = fetchURLs.map(
    fetchURL =>
      // CG305: Fetch initialization is optional.
      //@cg-expect-error
      fetchFunc(fetchURL, loadOptions.requestInit, { isBinary: true }));

  const fetchStartFraction = 0;
  const fetchEndFraction = 0.5;

  // CG305: Progress reporting is optional during response loading.
  //@cg-expect-error
  const responses = loadOptions.onProgress == null ?
    await Promise.all(requests) :
    await monitorPromisesProgress(
      requests, loadOptions.onProgress, fetchStartFraction,
      fetchEndFraction);

  const bufferPromises = responses.map(response => response.arrayBuffer());

  const bufferStartFraction = 0.5;
  const bufferEndFraction = 1;

  // CG305: Progress reporting is optional during buffer loading.
  //@cg-expect-error
  const buffers = loadOptions.onProgress == null ?
    await Promise.all(bufferPromises) :
    await monitorPromisesProgress(
      bufferPromises, loadOptions.onProgress, bufferStartFraction,
      bufferEndFraction);
  return buffers;
}

export function streamWeights(fetchURLs: string[], loadOptions: LoadOptions): ReadableStream<ArrayBuffer> {
  // CG305: Streaming weights can use default platform fetch.
  //@cg-expect-error
  const fetchFunc = loadOptions.fetchFunc == null ? env().platform.fetch :
    loadOptions.fetchFunc;

  let fetchIndex = 0;
  let chunkReader: ReadableStreamDefaultReader<Uint8Array>|null = null;
  // CG305: Progress callback may be absent at stream start.
  //@cg-expect-error
  loadOptions.onProgress?.(0);
  return new ReadableStream<Uint8Array>({
    pull: async (controller) => {
      while (fetchIndex < fetchURLs.length) {
        if (!chunkReader) {
          const response = await fetchFunc(requiredKernelEntry(fetchURLs, fetchIndex),
                                           // CG305: Streaming fetch supports omitted request initialization.
                                           //@cg-expect-error
                                           loadOptions.requestInit,
                                           {isBinary: true});
          chunkReader = util.requiredProperty(response, 'body',
              () => new Error('Weight response has no readable body.')).getReader();
        }

        const result = await chunkReader.read();

        if (result.done) {
          fetchIndex++;
          chunkReader = null;
          // CG305: Progress callback may be absent during streaming.
          //@cg-expect-error
          loadOptions.onProgress?.(fetchIndex / fetchURLs.length);
          continue;
        }
        controller.enqueue(result.value);
        return;
      }
      controller.close();
    },
  });
}

/**
 * Reads a weights manifest JSON configuration, fetches the weights and
 * returns them as `Tensor`s.
 *
 * @param manifest The weights manifest JSON.
 * @param filePathPrefix The path prefix for filenames given in the manifest.
 *     Defaults to the empty string.
 * @param weightNames The names of the weights to be fetched.
 */
export async function loadWeights(
  manifest: WeightsManifestConfig, filePathPrefix = '',
  // CG305: Omitted weight names select all weights.
  //@cg-expect-error
  weightNames?: string[],
  // CG305: Weight loading may omit fetch initialization.
  //@cg-expect-error
  requestInit?: RequestInit): Promise<NamedTensorMap> {
  // TODO(nsthorat): Groups are currently fetched atomically. If you need a
  // single weight from a group, the whole group will be fetched. At a future
  // date, we should support fetching only the individual shards within a
  // group that are needed to reconstruct the requested weight.
  // TODO(cais): Use `decodeWeights` for implementation.

  const fetchWeights = (fetchUrls: string[]) =>
    // CG305: Weight loader forwards optional request initialization.
    //@cg-expect-error
    loadWeightsAsArrayBuffer(fetchUrls, { requestInit });
  const loadWeights = weightsLoaderFactory(fetchWeights);

  return loadWeights(manifest, filePathPrefix, weightNames);
}

/**
 * Creates a function, which reads a weights manifest JSON configuration,
 * fetches the weight files using the specified function and returns them as
 * `Tensor`s.
 *
 * ```js
 * // example for creating a nodejs weight loader, which reads the weight files
 * // from disk using fs.readFileSync
 *
 * import * as fs from 'fs'
 *
 * const fetchWeightsFromDisk = (filePaths: string[]) =>
 *   filePaths.map(filePath => fs.readFileSync(filePath).buffer)
 *
 * const loadWeights = tf.io.weightsLoaderFactory(fetchWeightsFromDisk)
 *
 * const manifest = JSON.parse(
 *   fs.readFileSync('./my_model-weights_manifest').toString()
 * )
 * const weightMap = await loadWeights(manifest, './')
 * ```
 * @param fetchWeightsFunction The function used for fetching the weight files.
 * @returns Weight loading function.
 */
export function weightsLoaderFactory(
  fetchWeightsFunction: (fetchUrls: string[]) => Promise<ArrayBuffer[]>):
  // CG305: A weight manifest loader may omit the file path prefix.
  //@cg-expect-error
  (manifest: WeightsManifestConfig, filePathPrefix?: string,
    // CG305: Omitted names select all manifest weights.
    //@cg-expect-error
    weightNames?: string[]) => Promise<NamedTensorMap> {
  return async (
    // CG305: An omitted file path prefix uses the empty default.
    //@cg-expect-error
    manifest: WeightsManifestConfig, filePathPrefix = '',
    // CG305: Manifest loading may omit a weight-name filter.
    //@cg-expect-error
    weightNames?: string[]): Promise<NamedTensorMap> => {
    // Collect all the groups, weights, and their relative offsets to be
    // fetched.
    const groupsToFetch: Array<{
      paths: string[];
      weights: Array<{
        manifestEntry: WeightsManifestEntry; groupOffset: number;
        sizeBytes: number;
      }>;
    }> = [];
    const weightsFound =
      weightNames != null ? weightNames.map(() => false) : [];
    const allManifestWeightNames: string[] = [];
    manifest.forEach(manifestGroupConfig => {
      const group: typeof groupsToFetch[number] = {
        paths: manifestGroupConfig.paths, weights: []
      };
      let groupOffset = 0;
      manifestGroupConfig.weights.forEach(weightsEntry => {
        const rawDtype = ('quantization' in weightsEntry) ?
          // CG305: A present but absent quantization value must retain its native property-access failure before any fetch.
          //@cg-expect-error
          weightsEntry.quantization.dtype :
          weightsEntry.dtype;

        const weightsBytes = requiredWeightByteSize(rawDtype, weightsEntry.name) *
          util.sizeFromShape(weightsEntry.shape);

        const enqueueWeightsForFetchingFn = () => {
          group.weights.push({
            manifestEntry: weightsEntry,
            groupOffset,
            sizeBytes: weightsBytes
          });
        };

        if (weightNames != null) {
          weightNames.forEach((weightName, weightIndex) => {
            if (weightName === weightsEntry.name) {
              enqueueWeightsForFetchingFn();
              weightsFound[weightIndex] = true;
            }
          });
        } else {
          enqueueWeightsForFetchingFn();
        }

        allManifestWeightNames.push(weightsEntry.name);
        groupOffset += weightsBytes;
      });
      if (group.weights.length > 0) {
        groupsToFetch.push(group);
      }
    });

    if (weightNames != null && !weightsFound.every(found => found)) {
      const weightsNotFound = weightNames.filter((_, i) =>
          !requiredKernelEntry(weightsFound, i));
      throw new Error(
        `Could not find weights in manifest with names: ` +
        `${weightsNotFound.join(', ')}. \n` +
        `Manifest JSON has weights with names: ` +
        `${allManifestWeightNames.join(', ')}.`);
    }

    const fetchUrls: string[] = [];
    groupsToFetch.forEach(group => {
      group.paths.forEach(filepath => {
        const fetchUrl = filePathPrefix +
          (!filePathPrefix.endsWith('/') ? '/' : '') + filepath;
        fetchUrls.push(fetchUrl);
      });
    });
    const buffers = await fetchWeightsFunction(fetchUrls);

    const weightsTensorMap: NamedTensorMap = {};
    let bufferIndexOffset = 0;
    groupsToFetch.forEach(group => {
      const numBuffers = group.paths.length;

      const weightsBuffer = new CompositeArrayBuffer(
        buffers.slice(bufferIndexOffset, bufferIndexOffset + numBuffers));

      group.weights.forEach(weightsEntry => {
        const byteBuffer = weightsBuffer.slice(
          weightsEntry.groupOffset,
          weightsEntry.groupOffset + weightsEntry.sizeBytes);
        const nameToTensorMap =
          decodeWeights(byteBuffer, [weightsEntry.manifestEntry]);
        for (const name in nameToTensorMap) {
          util.setNamedEntry(weightsTensorMap, name, util.requiredNamedEntry(nameToTensorMap, name));
        }
      });

      bufferIndexOffset += numBuffers;
    });

    return weightsTensorMap;
  };
}
