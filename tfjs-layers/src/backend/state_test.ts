/**
 * @license
 * Copyright 2018 Google LLC
 *
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 * =============================================================================
 */

import {getUid} from '../backend/state';

describe('getUID ', () => {
  it('second UID is different.', () => {
    const name = 'def';
    const firstUID = getUid(name);
    const secondUID = getUid(name);
    expect(secondUID).not.toEqual(firstUID);
  });

  it('allocates distinct UIDs for inherited object property names', () => {
    for (const name of ['__proto__', 'constructor', 'toString']) {
      expect(getUid(name)).toBe(name + '1');
      expect(getUid(name)).toBe(name + '2');
    }
  });

  it('with no prefix works and returns different UIDs.', () => {
    const firstUID = getUid();
    const secondUID = getUid();
    expect(firstUID).not.toEqual(secondUID);
  });
});
