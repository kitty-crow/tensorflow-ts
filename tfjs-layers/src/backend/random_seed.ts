/**
 * @license
 * Copyright 2023 CodeSmith LLC
 *
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 * =============================================================================
 */

/**
 * Keeps track of seed and handles pseudorandomness
 * Instance created in BaseRandomLayer class
 * Utilized for random preprocessing layers
 */

export class RandomSeed {
  static className = 'RandomSeed';
  // CG305: An unset random seed must remain undefined instead of becoming a deterministic seed.
  //@cg-expect-error
  seed: number | undefined;
  // CG305: The constructor accepts an explicitly absent seed to retain unseeded randomness.
  //@cg-expect-error
  constructor(seed: number | undefined) { 
    // CG305: The seed is stored unchanged, including the absent state.
    //@cg-expect-error
    this.seed = seed; 
  }
  // CG305: The next seed remains undefined for an unseeded generator.
  //@cg-expect-error
  next(): number | undefined { 
    // CG305: An unseeded generator is deliberately distinguished from a configured seed.
    //@cg-expect-error
    if (this.seed === undefined) {
      // CG305: The unseeded path returns undefined without advancing deterministic state.
      //@cg-expect-error
      return undefined;
    }
    return this.seed++; 
  }
}
