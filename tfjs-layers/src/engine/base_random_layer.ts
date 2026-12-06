/**
 * @license
 * Copyright 2023 CodeSmith LLC
 *
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 * =============================================================================
 */

import { LayerArgs, Layer } from './topology';
import { RandomSeed } from '../backend/random_seed';
import {ValueError} from '../errors';
import { serialization } from '@tensorflow/tfjs-core';

export declare interface BaseRandomLayerArgs extends LayerArgs {
  // CG305: Omitted seed requests nondeterministic random generation.
  //@cg-expect-error
  seed?: number;
}

/** Shared options for random height and width transformations. */
export interface RandomResizeArgs extends BaseRandomLayerArgs {
  factor: number | [number, number];
  // CG305: Resize options may omit interpolation to select the layer default.
  //@cg-expect-error
  interpolation?: 'bilinear' | 'nearest';
  // CG305: Resize options may omit autoVectorize to select the layer default.
  //@cg-expect-error
  autoVectorize?: boolean;
}

/** Interpret a scalar as symmetric bounds or retain the two tuple entries. */
function readRandomResizeBounds(factor: RandomResizeArgs['factor']): [number, number] {
  if (Array.isArray(factor) && factor.length === 2) {
    return [factor[0], factor[1]];
  }
  if (Array.isArray(factor) || !(factor > 0)) {
    throw new ValueError(
        `Invalid factor: ${factor}. Must be positive number or tuple of 2 numbers`);
  }
  return [-factor, factor];
}

/** Validate the requested interpolation against the individual layer's methods. */
export function validateRandomResizeInterpolation(
    // CG305: The validator accepts the optional interpolation argument before the default is applied.
    //@cg-expect-error
    interpolation: RandomResizeArgs['interpolation'],
    methods: ReadonlySet<'bilinear'|'nearest'>): void {
  if (!!interpolation && !methods.has(interpolation)) {
    throw new ValueError(`Invalid interpolation parameter: ${interpolation} is not implemented`);
  }
}

/** Shared range validation for random height and width layers. */
export function randomResizeBounds(factor: RandomResizeArgs['factor']): [number, number] {
  const [lower, upper] = readRandomResizeBounds(factor);
  if (lower < -1.0 || upper < -1.0) {
    throw new ValueError(
        `factor must have values larger than -1. Got: ${factor}`);
  }
  if (upper < lower) {
    throw new ValueError(
        `factor cannot have upper bound less than lower bound.
        Got upper bound: ${upper}.
        Got lower bound: ${lower}
      `);
  }
  return [lower, upper];
}

export abstract class BaseRandomLayer extends Layer {
  // A layer handle the random number creation and savemodel behavior.
  /** @nocollapse */
  static className = 'BaseRandomLayer';
  protected randomGenerator: RandomSeed;

  constructor(args: BaseRandomLayerArgs) {
    super(args);
    // CG305: An omitted seed is forwarded to RandomSeed without coercion.
    //@cg-expect-error
    this.randomGenerator = new RandomSeed(args.seed);
  }

  override getConfig(): serialization.ConfigDict {
    const config: serialization.ConfigDict = {
      // CG305: Serialization preserves an absent seed rather than inventing one.
      //@cg-expect-error
      'seed': this.randomGenerator.seed
    };

    const baseConfig = super.getConfig();
    Object.assign(config, baseConfig);
    return config;
  }
}
