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

import {image, linalg, losses, spectral, signal, sparse, string} from './ops';
import {resizeBilinear} from './image/resize_bilinear';
import {nonMaxSuppressionWithScoreAsync} from './image/non_max_suppression_with_score_async';
import {qr} from './linalg/qr';
import {huberLoss} from './losses/huber_loss';
import {fft} from './spectral/fft';
import {stft} from './signal/stft';
import {sparseReshape} from './sparse/sparse_reshape';
import {staticRegexReplace} from './string/static_regex_replace';

describe('public operation namespaces', () => {
  it('retains image member ordering and operation identity', () => {
    expect(Object.keys(image)).toEqual([
      'flipLeftRight', 'grayscaleToRGB', 'resizeNearestNeighbor',
      'resizeBilinear', 'rgbToGrayscale', 'rotateWithOffset', 'cropAndResize',
      'nonMaxSuppression', 'nonMaxSuppressionAsync',
      'nonMaxSuppressionWithScore', 'nonMaxSuppressionWithScoreAsync',
      'nonMaxSuppressionPadded', 'nonMaxSuppressionPaddedAsync',
      'threshold', 'transform'
    ]);
    expect(image.resizeBilinear).toBe(resizeBilinear);
    expect(image.nonMaxSuppressionWithScoreAsync).toBe(nonMaxSuppressionWithScoreAsync);
  });

  it('retains the original functions in each domain', () => {
    expect(linalg.qr).toBe(qr);
    expect(losses.huberLoss).toBe(huberLoss);
    expect(spectral.fft).toBe(fft);
    expect(signal.stft).toBe(stft);
    expect(sparse.sparseReshape).toBe(sparseReshape);
    expect(string.staticRegexReplace).toBe(staticRegexReplace);
  });
});
