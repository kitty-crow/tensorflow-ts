/**
 * @license
 * Copyright 2018 Google LLC.
 *
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 * =============================================================================
 */

import {version_converter} from './index';
import {test_util} from '@tensorflow/tfjs-core';

describe('tfjs-core version consistency', () => {
  it('dev-peer match', () => {
    // tslint:disable-next-line:no-require-imports
    // CG305: The untyped JSON module is checked by requiredTestManifestString below.
    //@cg-expect-error
    const manifest: {} = require('tfjs-converter/package.json');
    const tfjsCoreDevDepVersion = test_util.requiredTestManifestString(
        manifest, 'devDependencies', '@tensorflow/tfjs-core');
    const tfjsCorePeerDepVersion = test_util.requiredTestManifestString(
        manifest, 'peerDependencies', '@tensorflow/tfjs-core');
    expect(tfjsCoreDevDepVersion).toEqual(tfjsCorePeerDepVersion);
  });

  it('version.ts matches package version', () => {
    // tslint:disable-next-line:no-require-imports
    // CG305: The untyped package manifest is checked before comparing its version.
    //@cg-expect-error
    const manifest: {} = require('tfjs-converter/package.json');
    const expected = test_util.requiredTestManifestString(manifest, 'version');
    expect(version_converter).toBe(expected);
  });
});
