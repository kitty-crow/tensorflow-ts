/**
 * @license
 * Copyright 2018 Google LLC. All Rights Reserved.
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
 *
 * =============================================================================
 */

import {iteratorFromConcatenated, iteratorFromFunction, iteratorFromItems} from './lazy_iterator';

describe('chained iterator stream transitions', () => {
  it('skips empty streams and preserves concurrent read order and exhaustion', async () => {
    const chain = iteratorFromConcatenated(iteratorFromItems([
      iteratorFromItems<number>([]), iteratorFromItems([1, 2]),
      iteratorFromItems<number>([]), iteratorFromItems([3])
    ]));
    const results = await Promise.all([chain.next(), chain.next(), chain.next(), chain.next()]);
    expect(results).toEqual([
      {value: 1, done: false}, {value: 2, done: false},
      {value: 3, done: false}, {value: null, done: true}
    ]);
    expect(await chain.next()).toEqual({value: null, done: true});
  });

  it('reports the upstream iterator without consuming a stream', async () => {
    let reads = 0;
    const outer = iteratorFromFunction(() => {
      reads++;
      return {value: iteratorFromItems([7]), done: false};
    });
    const chain = iteratorFromConcatenated(outer);
    expect(chain.summary()).toBe(outer.summary() + ' -> Chained');
    expect(reads).toBe(0);
    expect(await chain.next()).toEqual({value: 7, done: false});
    expect(reads).toBe(1);
  });

  it('wraps each new stream with the supplied error handler', async () => {
    const failure = new Error('stream failure');
    let calls = 0;
    const stream = iteratorFromFunction<number, null>(() => {
      if (calls++ === 0) {
        throw failure;
      }
      return {value: null, done: true};
    });
    const handler = jasmine.createSpy('handler').and.returnValue(true);
    const chain = iteratorFromConcatenated(
        iteratorFromItems([stream, iteratorFromItems([7])]), handler);
    expect(await chain.next()).toEqual({value: 7, done: false});
    expect(handler).toHaveBeenCalledOnceWith(failure);
    expect(await chain.next()).toEqual({value: null, done: true});
  });
});
