/**
 * @license
 * Copyright 2018 Google LLC
 *
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 * =============================================================================
 */

import {AssertionError, AttributeError, IndexError, NotImplementedError, RuntimeError, ValueError} from './errors';

describe('Error classes', () => {
  // tslint:disable-next-line:variable-name
  for (const SomeClass of [AttributeError, RuntimeError, ValueError, NotImplementedError, AssertionError, IndexError]) {
    it('pass instanceof tests.', () => {
      const msg = 'Some message';
      const e = new SomeClass(msg);
      expect(e.message).toEqual(msg);
      expect(e instanceof SomeClass).toBe(true);
    });
    it('preserves an omitted message and the Error prototype', () => {
      const error = new SomeClass();
      expect(error instanceof Error).toBe(true);
      expect(error instanceof SomeClass).toBe(true);
      expect((Object.getOwnPropertyDescriptor(error, 'message') ?? null) !== null).toBe(false);
      expect((Object.getOwnPropertyDescriptor(new SomeClass(''), 'message') ?? null) !== null).toBe(true);
    });
  }
});
