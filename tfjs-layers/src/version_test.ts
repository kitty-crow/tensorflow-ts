/**
 * @license
 * Copyright 2018 Google LLC
 *
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 * =============================================================================
 */

// tslint:disable-next-line:no-require-imports
import {version_layers} from './index';
import {test_util} from '@tensorflow/tfjs-core';

describe('tfjs-core version consistency', () => {
  it('version.ts matches package version', () => {
    // tslint:disable-next-line:no-require-imports
    // CG305: The package JSON module is checked with requiredTestManifestString.
    //@cg-expect-error
    const manifest: {} = require('../package.json');
    const expected = test_util.requiredTestManifestString(manifest, 'version');
    expect(version_layers).toBe(expected);
  });
});
