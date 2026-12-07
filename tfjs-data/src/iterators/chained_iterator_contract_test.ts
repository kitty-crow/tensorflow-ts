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

import {ByteChunkIterator} from './byte_chunk_iterator';
import {FileChunkIterator} from './file_chunk_iterator';
import {iteratorFromConcatenated, LazyIterator, iteratorFromFunction, iteratorFromItems, iteratorFromZipped, ZipMismatchMode} from './lazy_iterator';
import {test_util} from '@tensorflow/tfjs-core';
import {RingBuffer} from '../util/ring_buffer';
import {array, datasetFromIteratorFn} from '../dataset';
import {GrowingRingBuffer} from '../util/growing_ring_buffer';

describe('dataset filter size contracts', () => {
  it('retains unbounded size and treats a finite filtered size as unknown', () => {
    expect(array([1, 2]).filter(value => value > 1).size).toBeNull();
    const infinite = datasetFromIteratorFn(
        async () => iteratorFromFunction(() => ({value: 1, done: false})),
        Infinity);
    expect(infinite.filter(value => value > 1).size).toBe(Infinity);
  });
});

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

describe('zip iterator exhaustion policy', () => {
  const pair = (mode: ZipMismatchMode) => iteratorFromZipped<number[]>(
      [iteratorFromItems([1]), iteratorFromItems([2, 3])], mode);

  it('reports the first partial exhaustion at the correct element in FAIL mode', async () => {
    const zip = pair(ZipMismatchMode.FAIL);
    expect(await zip.next()).toEqual({value: [1, 2], done: false});
    expect(await test_util.rejectedErrorMessage(zip.next())).toBe(
        'Zipped streams should have the same length. Mismatched at element 1.');
  });

  it('ends at the first exhausted leaf in SHORTEST mode', async () => {
    const zip = pair(ZipMismatchMode.SHORTEST);
    expect(await zip.next()).toEqual({value: [1, 2], done: false});
    expect(await zip.next()).toEqual({value: null, done: true});
  });

  it('retains null leaves in LONGEST mode and ends when all are exhausted', async () => {
    const zip = pair(ZipMismatchMode.LONGEST);
    expect(await zip.next()).toEqual({value: [1, 2], done: false});
    expect(await zip.next()).toEqual({value: [null, 3], done: false});
    expect(await zip.next()).toEqual({value: null, done: true});
  });

  it('treats simultaneous exhaustion as normal in FAIL mode', async () => {
    const zip = iteratorFromZipped<number[]>(
        [iteratorFromItems([1]), iteratorFromItems([2])], ZipMismatchMode.FAIL);
    expect(await zip.next()).toEqual({value: [1, 2], done: false});
    expect(await zip.next()).toEqual({value: null, done: true});
  });
});

describe('ring storage and array iteration presence contracts', () => {
  it('preserves sparse values without treating them as exhaustion', async () => {
    const items = new Array<number>(2);
    items[1] = 7;
    const iterator = iteratorFromItems(items);
    const first = await iterator.next();
    expect(first.done ?? null).toBeFalse();
    expect(first.value).toBeNull();
    expect(await iterator.next()).toEqual({value: 7, done: false});
    expect(await iterator.next()).toEqual({value: null, done: true});
  });
  it('preserves undefined payloads through pop, shift and shuffle removal', () => {
    const ring = new RingBuffer<number>(3);
    ring.pushAll(new Array<number>(1));
    ring.push(7);
    expect(ring.shift()).toBeUndefined();
    expect(ring.pop()).toBe(7);
    ring.push(2);
    ring.pushAll(new Array<number>(1));
    expect(ring.shuffleExcise(1)).toBeUndefined();
    expect(ring.pop()).toBe(2);
    expect(ring.isEmpty()).toBeTrue();
    expect(() => ring.shift()).toThrowError(/empty/);
  });
  it('retains occupied slots and order when a growing ring expands', () => {
    const ring = new GrowingRingBuffer<number>();
    ring.pushAll(new Array<number>(1));
    for (let i = 0; i < 40; i++) {
      ring.push(i);
    }
    expect(ring.length()).toBe(41);
    expect(ring.shift()).toBeUndefined();
    for (let i = 0; i < 40; i++) {
      expect(ring.shift()).toBe(i);
    }
    expect(ring.isEmpty()).toBeTrue();
  });
});


class TestByteChunks extends ByteChunkIterator {
  constructor(private readonly upstream: LazyIterator<Uint8Array>) {
    super();
  }
  summary() {
    return 'Test byte chunks';
  }
  next(): Promise<IteratorResult<Uint8Array, null>> {
    return this.upstream.next();
  }
}

describe('stream decoding and split boundaries', () => {
  it('decodes split multibyte characters, emits the final carryover once and retains read order', async () => {
    const bytes = new TextEncoder().encode('a€\nb\nlast');
    const lines = new FileChunkIterator(bytes, {chunkSize: 2}).decodeUTF8().split('\n');
    expect(await Promise.all([lines.next(), lines.next(), lines.next(), lines.next()]))
        .toEqual([{value: 'a€', done: false}, {value: 'b', done: false},
          {value: 'last', done: false}, {value: null, done: true}]);
    expect(await lines.next()).toEqual({value: null, done: true});
  });

  it('accepts yielded chunks without a done property and drops the terminal empty carryover', async () => {
    let calls = 0;
    const upstream = iteratorFromFunction<Uint8Array, null>((): IteratorResult<Uint8Array, null> => {
      if (calls++ === 0) {
        return {value: new TextEncoder().encode('a\n\nb\n')};
      }
      return {value: null, done: true};
    });
    const lines = new TestByteChunks(upstream).decodeUTF8().split('\n');
    expect(await lines.toArrayForTest()).toEqual(['a', '', 'b']);
    expect(await lines.next()).toEqual({value: null, done: true});
  });

  it('propagates the upstream rejection without emitting an unfinished line', async () => {
    let calls = 0;
    const failure = new Error('byte source failed');
    const upstream = iteratorFromFunction<Uint8Array, null>(async (): Promise<IteratorResult<Uint8Array, null>> => {
      if (calls++ === 0) {
        return {value: new TextEncoder().encode('partial'), done: false};
      }
      throw failure;
    });
    const lines = new TestByteChunks(upstream).decodeUTF8().split('\n');
    expect(await test_util.rejectedErrorMessage(lines.next())).toBe('byte source failed');
    expect(calls).toBe(2);
  });
});
