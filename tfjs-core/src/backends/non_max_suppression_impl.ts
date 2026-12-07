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

import type {NonMaxSuppressionV3Attrs, NonMaxSuppressionV4Attrs, NonMaxSuppressionV5Attrs} from '../kernel_names';
import type {TensorInfo} from '../tensor_info';
import {TypedArray} from '../types';
import {requiredNumericEntry} from '../util_base';
import {binaryInsert} from './non_max_suppression_util';

/**
 * Implementation of the NonMaxSuppression kernel shared between webgl and cpu.
 */
interface Candidate {
  score: number;
  boxIndex: number;
  suppressBeginIndex: number;
}

interface NonMaxSuppressionResult {
  selectedIndices: number[];
  // CG305: Only V5 exposes selected scores; retain the versioned result shape.
  //@cg-expect-error
  selectedScores?: number[];
  // CG305: Only V4 exposes the valid output count; other versions omit it.
  //@cg-expect-error
  validOutputs?: number;
}

export function nonMaxSuppressionV3Impl(
    boxes: TypedArray, scores: TypedArray, maxOutputSize: number,
    iouThreshold: number, scoreThreshold: number): NonMaxSuppressionResult {
  const {selectedIndices} = nonMaxSuppressionImpl_(
      boxes, scores, maxOutputSize, iouThreshold, scoreThreshold,
      0 /* softNmsSigma */);
  return {selectedIndices};
}

export function nonMaxSuppressionV4Impl(
    boxes: TypedArray, scores: TypedArray, maxOutputSize: number,
    iouThreshold: number, scoreThreshold: number,
    padToMaxOutputSize: boolean):
    NonMaxSuppressionResult & {validOutputs: number} {
  const {selectedIndices, validOutputs} = nonMaxSuppressionImpl_(
      boxes, scores, maxOutputSize, iouThreshold, scoreThreshold,
      0 /* softNmsSigma */, padToMaxOutputSize);
  return {selectedIndices, validOutputs};
}

export function nonMaxSuppressionV5Impl(
    boxes: TypedArray, scores: TypedArray, maxOutputSize: number,
    iouThreshold: number, scoreThreshold: number,
    softNmsSigma: number):
    NonMaxSuppressionResult & {selectedScores: number[]} {
  const {selectedIndices, selectedScores} = nonMaxSuppressionImpl_(
      boxes, scores, maxOutputSize, iouThreshold, scoreThreshold, softNmsSigma);
  return {selectedIndices, selectedScores};
}

function nonMaxSuppressionImpl_(
    boxes: TypedArray, scores: TypedArray, maxOutputSize: number,
    iouThreshold: number, scoreThreshold: number, softNmsSigma: number,
    padToMaxOutputSize = false): {
  selectedIndices: number[],
  selectedScores: number[],
  validOutputs: number
} {
  // The list is sorted in ascending order, so that we can always pop the
  // candidate with the largest score in O(1) time.
  const candidates: Candidate[] = [];

  for (let i = 0; i < scores.length; i++) {
    const score = requiredNumericEntry(scores, i);
    if (score > scoreThreshold) {
      candidates.push({score, boxIndex: i, suppressBeginIndex: 0});
    }
  }

  candidates.sort(ascendingComparator);

  // If softNmsSigma is 0, the outcome of this algorithm is exactly same as
  // before.
  const scale = softNmsSigma > 0 ? (-0.5 / softNmsSigma) : 0.0;

  const selectedIndices: number[] = [];
  const selectedScores: number[] = [];

  while (selectedIndices.length < maxOutputSize && candidates.length > 0) {
    const candidate = candidates.pop() ?? null;
    if (candidate == null) {
      throw new Error('Missing non-max suppression candidate.');
    }
    const {score: originalScore, boxIndex, suppressBeginIndex} = candidate;

    if (originalScore < scoreThreshold) {
      break;
    }

    // Overlapping boxes are likely to have similar scores, therefore we
    // iterate through the previously selected boxes backwards in order to
    // see if candidate's score should be suppressed. We use
    // suppressBeginIndex to track and ensure a candidate can be suppressed
    // by a selected box no more than once. Also, if the overlap exceeds
    // iouThreshold, we simply ignore the candidate.
    let ignoreCandidate = false;
    for (let j = selectedIndices.length - 1; j >= suppressBeginIndex; --j) {
      const iou = intersectionOverUnion(boxes, boxIndex, requiredNumericEntry(selectedIndices, j));

      if (iou >= iouThreshold) {
        ignoreCandidate = true;
        break;
      }

      candidate.score =
          candidate.score * suppressWeight(iouThreshold, scale, iou);

      if (candidate.score <= scoreThreshold) {
        break;
      }
    }

    // At this point, if `candidate.score` has not dropped below
    // `scoreThreshold`, then we know that we went through all of the
    // previous selections and can safely update `suppressBeginIndex` to the
    // end of the selected array. Then we can re-insert the candidate with
    // the updated score and suppressBeginIndex back in the candidate list.
    // If on the other hand, `candidate.score` has dropped below the score
    // threshold, we will not add it back to the candidates list.
    candidate.suppressBeginIndex = selectedIndices.length;

    if (ignoreCandidate) {
      continue;
    }
    // An unchanged score passes all suppression checks.
    if (candidate.score === originalScore) {
      selectedIndices.push(boxIndex);
      selectedScores.push(candidate.score);
      continue;
    }
    // A reduced score may still qualify after another comparison.
    if (candidate.score > scoreThreshold) {
      binaryInsert(candidates, candidate, ascendingComparator);
    }
  }

  // NonMaxSuppressionV4 feature: padding output to maxOutputSize.
  const validOutputs = selectedIndices.length;
  const elemsToPad = maxOutputSize - validOutputs;

  if (padToMaxOutputSize && elemsToPad > 0) {
    selectedIndices.push(...new Array<number>(elemsToPad).fill(0));
    selectedScores.push(...new Array<number>(elemsToPad).fill(0.0));
  }

  // Every internal run computes these values. The versioned entry points
  // expose only the keys belonging to their existing public result contract.
  return {selectedIndices, selectedScores, validOutputs};
}

function intersectionOverUnion(boxes: TypedArray, i: number, j: number) {
  const iCoord = boxes.subarray(i * 4, i * 4 + 4);
  const jCoord = boxes.subarray(j * 4, j * 4 + 4);
  const yminI = Math.min(requiredNumericEntry(iCoord, 0), requiredNumericEntry(iCoord, 2));
  const xminI = Math.min(requiredNumericEntry(iCoord, 1), requiredNumericEntry(iCoord, 3));
  const ymaxI = Math.max(requiredNumericEntry(iCoord, 0), requiredNumericEntry(iCoord, 2));
  const xmaxI = Math.max(requiredNumericEntry(iCoord, 1), requiredNumericEntry(iCoord, 3));
  const yminJ = Math.min(requiredNumericEntry(jCoord, 0), requiredNumericEntry(jCoord, 2));
  const xminJ = Math.min(requiredNumericEntry(jCoord, 1), requiredNumericEntry(jCoord, 3));
  const ymaxJ = Math.max(requiredNumericEntry(jCoord, 0), requiredNumericEntry(jCoord, 2));
  const xmaxJ = Math.max(requiredNumericEntry(jCoord, 1), requiredNumericEntry(jCoord, 3));
  const areaI = (ymaxI - yminI) * (xmaxI - xminI);
  const areaJ = (ymaxJ - yminJ) * (xmaxJ - xminJ);
  if (areaI <= 0 || areaJ <= 0) {
    return 0.0;
  }
  const intersectionYmin = Math.max(yminI, yminJ);
  const intersectionXmin = Math.max(xminI, xminJ);
  const intersectionYmax = Math.min(ymaxI, ymaxJ);
  const intersectionXmax = Math.min(xmaxI, xmaxJ);
  const intersectionArea = Math.max(intersectionYmax - intersectionYmin, 0.0) *
      Math.max(intersectionXmax - intersectionXmin, 0.0);
  return intersectionArea / (areaI + areaJ - intersectionArea);
}

// A Gaussian penalty function, this method always returns values in [0, 1].
// The weight is a function of similarity, the more overlap two boxes are, the
// smaller the weight is,meaning highly overlapping boxes will be significantly
// penalized. On the other hand, a non-overlapping box will not be penalized.
function suppressWeight(iouThreshold: number, scale: number, iou: number) {
  const weight = Math.exp(scale * iou * iou);
  return iou <= iouThreshold ? weight : 0.0;
}

function ascendingComparator(c1: Candidate, c2: Candidate) {
  // For objects with same scores, we make the object with the larger index go
  // first. In an array that pops from the end, this means that the object with
  // the smaller index will be popped first. This ensures the same output as
  // the TensorFlow python version.
  return (c1.score - c2.score) ||
      ((c1.score === c2.score) && (c2.boxIndex - c1.boxIndex));
}

/** NMS allocates only integer indices/counts and floating point scores. */
interface NmsTensorAllocator {
  makeTensorInfo(
      shape: number[], dtype: 'int32'|'float32',
      values: Int32Array|Float32Array): TensorInfo;
}

function makeNmsSelectedIndices(
    backend: NmsTensorAllocator, indices: number[]): TensorInfo {
  return backend.makeTensorInfo(
      [indices.length], 'int32', new Int32Array(indices));
}

/** Execute hard NMS after the backend-specific operand checks and readback. */
export function runNmsV3Kernel(
    values: [TypedArray, TypedArray], attrs: NonMaxSuppressionV3Attrs,
    backend: NmsTensorAllocator): TensorInfo {
  const {selectedIndices} = nonMaxSuppressionV3Impl(
      values[0], values[1], attrs.maxOutputSize, attrs.iouThreshold,
      attrs.scoreThreshold);
  return makeNmsSelectedIndices(backend, selectedIndices);
}

/** V4 returns padded indices followed by a scalar count of valid outputs. */
export function runNmsV4Kernel(
    values: [TypedArray, TypedArray], attrs: NonMaxSuppressionV4Attrs,
    backend: NmsTensorAllocator): [TensorInfo, TensorInfo] {
  const {selectedIndices, validOutputs} = nonMaxSuppressionV4Impl(
      values[0], values[1], attrs.maxOutputSize, attrs.iouThreshold,
      attrs.scoreThreshold, attrs.padToMaxOutputSize);
  return [
    makeNmsSelectedIndices(backend, selectedIndices),
    backend.makeTensorInfo([], 'int32', new Int32Array([validOutputs]))
  ];
}

/** V5 returns indices followed by the corresponding soft-NMS scores. */
export function runNmsV5Kernel(
    values: [TypedArray, TypedArray], attrs: NonMaxSuppressionV5Attrs,
    backend: NmsTensorAllocator): [TensorInfo, TensorInfo] {
  const {selectedIndices, selectedScores} = nonMaxSuppressionV5Impl(
      values[0], values[1], attrs.maxOutputSize, attrs.iouThreshold,
      attrs.scoreThreshold, attrs.softNmsSigma);
  return [
    makeNmsSelectedIndices(backend, selectedIndices),
    backend.makeTensorInfo(
        [selectedScores.length], 'float32', new Float32Array(selectedScores))
  ];
}
