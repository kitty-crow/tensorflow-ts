/**
 * @license
 * Copyright 2023 CodeSmith LLC
 *
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 * =============================================================================
 */

import {RandomSeed} from './random_seed';
import {describeMathCPUAndGPU} from '../utils/test_utils';

describeMathCPUAndGPU('RandomSeed', () => {
  it('Checking if RandomSeed class handles pseudo randomness.', () => {
    const randomSeed = new RandomSeed(42);
    const firstSeed = randomSeed.seed ?? null;
    randomSeed.next();
    const secondSeed = randomSeed.seed ?? null;
    expect(firstSeed).not.toBeNull();
    expect(secondSeed).not.toBeNull();
    expect(firstSeed).not.toEqual(secondSeed);
  });
  it('Checking if RandomSeed class handles undefined seed.', () => {
    // CG305: The test explicitly constructs an unseeded generator.
    //@cg-expect-error
    const randomSeed = new RandomSeed(undefined);
    // CG305: The fixture checks the actual initial absent seed value.
    //@cg-expect-error
    const firstSeed = randomSeed.seed;
    // CG305: The fixture checks that advancing an unseeded generator still returns absence.
    //@cg-expect-error
    const secondSeed = randomSeed.next();
    // CG305: The first seed must remain undefined, not a numeric seed.
    //@cg-expect-error
    expect(firstSeed).toBeUndefined();
    // CG305: The next seed must remain undefined, not a numeric seed.
    //@cg-expect-error
    expect(secondSeed).toBeUndefined();
  });
});
