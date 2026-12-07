/**
 * @license
 * Copyright 2023 CodeSmith LLC
 *
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 * =============================================================================
 */

import { image, Rank, serialization, Tensor, tidy } from '@tensorflow/tfjs-core';
import { getExactlyOneTensor, getExactlyOneShape } from '../../utils/types_utils';
import { requiredElement } from '../../utils/generic_utils';
import { Shape } from '../../keras_format/common';
import { Kwargs } from '../../types';
import { BaseRandomLayer, randomResizeBounds, validateRandomResizeInterpolation } from '../../engine/base_random_layer';
import { randomUniform, util } from '@tensorflow/tfjs-core';
import type {RandomResizeArgs as RandomHeightArgs} from '../../engine/base_random_layer';

export type {RandomResizeArgs as RandomHeightArgs} from '../../engine/base_random_layer';

const INTERPOLATION_KEYS = ['bilinear', 'nearest'] as const;
export const INTERPOLATION_METHODS = new Set(INTERPOLATION_KEYS);
type InterpolationType = typeof INTERPOLATION_KEYS[number];

/**
 * Preprocessing Layer with randomly varies image during training
 *
 * This layer randomly adjusts the height of a
 * batch of images by a random factor.
 *
 * The input should be a 3D (unbatched) or
 * 4D (batched) tensor in the `"channels_last"` image data format. Input pixel
 * values can be of any range (e.g. `[0., 1.)` or `[0, 255]`) and of integer
 * or floating point dtype. By default, the layer will output floats.
 *
 * tf methods implemented in tfjs: 'bilinear', 'nearest',
 * tf methods unimplemented in tfjs: 'bicubic', 'area', 'lanczos3', 'lanczos5',
 *                                   'gaussian', 'mitchellcubic'
 *
 */

export class RandomHeight extends BaseRandomLayer {
  /** @nocollapse */
  static override className = 'RandomHeight';
  private readonly factor: number | [number, number];
  // CG305: An explicitly falsy interpolation leaves the field absent, unlike omission which selects bilinear.
  //@cg-expect-error
  private readonly interpolation?: InterpolationType;
  private heightLower: number;
  private heightUpper: number;
  private imgWidth: number;
  private heightFactor: Tensor<Rank.R1>;

  constructor(args: RandomHeightArgs) {
    super(args);
    const {factor, interpolation = 'bilinear'} = args;

    this.factor = factor;

    [this.heightLower, this.heightUpper] = randomResizeBounds(this.factor);

    validateRandomResizeInterpolation(interpolation, INTERPOLATION_METHODS);
    if (interpolation) {
      this.interpolation = interpolation;
    }
  }

  override getConfig(): serialization.ConfigDict {
    const config: serialization.ConfigDict = {
      'factor': this.factor,
      // CG305: Preserve the original absent config value, including JSON omission for explicit null input.
      //@cg-expect-error
      'interpolation': this.interpolation,
    };

    const baseConfig = super.getConfig();
    Object.assign(config, baseConfig);
    return config;
  }

  override computeOutputShape(inputShape: Shape|Shape[]): Shape|Shape[] {
    inputShape = getExactlyOneShape(inputShape);
    const numChannels = requiredElement(inputShape, 2);
    return [-1, this.imgWidth, numChannels];
  }

  override call(inputs: Tensor<Rank.R3>|Tensor<Rank.R4>,
    kwargs: Kwargs): Tensor[]|Tensor {

    return tidy(() => {
      const input = getExactlyOneTensor(inputs);
      this.imgWidth = util.requiredNumericEntry(input.shape, input.shape.length - 2);
      const imgHeight = util.requiredNumericEntry(input.shape, input.shape.length - 3);

      this.heightFactor = randomUniform([1],
        (1.0 + this.heightLower), (1.0 + this.heightUpper),
        'float32', this.randomGenerator.next() ?? null
      );

      let adjustedHeight = util.requiredNumericEntry(this.heightFactor.dataSync(), 0) * imgHeight;
      adjustedHeight = Math.round(adjustedHeight);

      const size:[number, number] = [adjustedHeight, this.imgWidth];

      switch (this.interpolation ?? null) {
        case 'bilinear':
          return image.resizeBilinear(inputs, size);
        case 'nearest':
          return image.resizeNearestNeighbor(inputs, size);
        default: {
          const {interpolation = 'undefined'} = this;
          throw new Error(`Interpolation is ${interpolation}
          but only ${[...INTERPOLATION_METHODS]} are supported`);
        }
      }
    });
  }
}

serialization.registerClass(RandomHeight);
