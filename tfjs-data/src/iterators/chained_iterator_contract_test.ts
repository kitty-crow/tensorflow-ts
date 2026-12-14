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

import {test_util as fixtureChecks} from '@tensorflow/tfjs-core';
import {ByteChunkIterator} from './byte_chunk_iterator';
import {FileChunkIterator} from './file_chunk_iterator';
import {iteratorFromConcatenated, LazyIterator, iteratorFromFunction, iteratorFromItems, iteratorFromZipped, ZipMismatchMode} from './lazy_iterator';
import {env, test_util} from '@tensorflow/tfjs-core';
import {func, generator, microphone, webcam} from '../readers';
import {MicrophoneIterator} from './microphone_iterator';
import {MicrophoneConfig, WebcamConfig} from '../types';
import {WebcamIterator} from './webcam_iterator';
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


describe('column-major arbitrary leaf contracts', () => {
  it('keeps row order, inherited and missing peer fields and partial batches', async () => {
    const second = {value: 2};
    expect(Reflect.setPrototypeOf(second, {inherited: 8})).toBeTrue();
    const rows: Array<Record<string, number>> = [{value: 1, inherited: 7, missing: 9}, second, {value: 3}];
    const batches = iteratorFromItems(rows).columnMajorBatch(2);
    const first = await batches.next();
    expect(fixtureChecks.requiredTestProperty(first, "done")).toBeFalse();
    expect(first.value).toEqual({value: [1, 2], inherited: [7, 8], missing: Array.from([9, ...new Array<number>(1)])});
    expect(await batches.next()).toEqual({value: {value: [3]}, done: false});
    expect(await batches.next()).toEqual({value: null, done: true});
    expect(await iteratorFromItems([1, 2, 3]).columnMajorBatch(2, false).toArray())
        .toEqual([[1, 2]]);
  });

  it('accepts explicitly typed callbacks, arbitrary leaves and original asynchronous errors', async () => {
    const marker = {fixture: true};
    const calls: number[][] = [];
    const mapped = iteratorFromItems([1, 2, 3]).columnMajorBatch(2, true, (xs: number[]) => {
      calls.push(xs);
      return {value: marker, recurse: false};
    });
    expect(calls.length).toBe(0);
    expect((await mapped.next()).value).toBe(marker);
    expect((await mapped.next()).value).toBe(marker);
    expect(calls).toEqual([[1, 2], [3]]);
    expect(await mapped.next()).toEqual({value: null, done: true});
    const emptyLeaf = {value: 1, recurse: false};
    Reflect.deleteProperty(emptyLeaf, 'value');
    Object.defineProperty(emptyLeaf, 'value', {});
    const missing = await iteratorFromItems([1]).columnMajorBatch(1, true,
        () => emptyLeaf).next();
    expect(fixtureChecks.requiredTestProperty(missing, "done")).toBeFalse();
    expect(missing.value).toBeUndefined();
    const failure = new Error('custom zip failure');
    const broken = iteratorFromItems([1]).columnMajorBatch(1, true, () => {throw failure;});
    expect(await fixtureChecks.rejectedError(broken.next())).toEqual(failure);
  });
});

describe('reader forwarding and arbitrary return values', () => {
  it('drops arbitrary terminal values and preserves generator receiver and rejection', async () => {
    let calls = 0;
    const terminal = Symbol('terminal');
    const values = func<number, symbol>(() => {
      calls++;
      if (calls === 1) {return {value: 4, done: false};}
      return {value: terminal, done: true};
    });
    expect(await values.toArray()).toEqual([4]);
    const error = new Error('generator rejection');
    const iterator = {
      count: 0,
      async next(): Promise<IteratorResult<number, symbol>> {
        expect(Object.is(this, iterator)).toBeTrue();
        this.count++;
        if (this.count === 1) {return {value: 5, done: false};}
        throw error;
      }
    };
    const reader = await generator(() => iterator).iterator();
    expect(await reader.next()).toEqual({value: 5, done: false});
    expect(await fixtureChecks.rejectedError(reader.next())).toEqual(error);
  });

  it('forwards omitted and explicit null capture inputs to the original factory boundary', async () => {
    const error = new Error('capture factory rejection');
    const omitted = Symbol('omitted capture argument');
    const camCalls: Array<{
      arity: number;
      video: HTMLVideoElement|null|typeof omitted;
      config: WebcamConfig|null|typeof omitted;
    }> = [];
    const micCalls: Array<{
      arity: number;
      config: MicrophoneConfig|null|typeof omitted;
    }> = [];
    spyOn(WebcamIterator, 'create').and.callFake(function(
        video: HTMLVideoElement|null|typeof omitted = omitted,
        config: WebcamConfig|null|typeof omitted = omitted) {
      camCalls.push({arity: arguments.length, video, config});
      return Promise.reject(error);
    });
    spyOn(MicrophoneIterator, 'create').and.callFake(function(
        config: MicrophoneConfig|null|typeof omitted = omitted) {
      micCalls.push({arity: arguments.length, config});
      return Promise.reject(error);
    });
    expect(await fixtureChecks.rejectedError(webcam())).toEqual(error);
    expect(await fixtureChecks.rejectedError(webcam(null, null))).toEqual(error);
    expect(await fixtureChecks.rejectedError(microphone())).toEqual(error);
    expect(await fixtureChecks.rejectedError(microphone(null))).toEqual(error);
    expect(camCalls).toEqual([
      {arity: 2, video: omitted, config: omitted},
      {arity: 2, video: null, config: null}
    ]);
    expect(micCalls).toEqual([
      {arity: 1, config: omitted}, {arity: 1, config: null}
    ]);
  });
});

describe('microphone frame and shutdown contracts', () => {
  it('preserves initialisation notification, empty frames and the first-track shutdown order', async () => {
    spyOn(env(), 'get').and.callThrough().withArgs('IS_BROWSER').and.returnValue(true);
    const start = spyOn(MicrophoneIterator.prototype, 'start').and.resolveTo();
    const mic = await MicrophoneIterator.create({fftSize: 16});
    start.and.callThrough();
    const events: string[] = [];
    const analyser = jasmine.createSpyObj<AnalyserNode>('analyser', ['getFloatFrequencyData', 'disconnect']);
    analyser.getFloatFrequencyData.and.callFake(data => {
      if (data.length) { data[0] = -Infinity; }
    });
    analyser.disconnect.and.callFake(() => {events.push('disconnect');});
    mic['analyser'] = analyser;
    mic['freqData'] = new Float32Array(0);
    const queue: Float32Array[] = [];
    mic['collectFrequencyFrame'](queue, () => {events.push('initialising');});
    expect(events).toEqual([]);
    mic['freqData'] = new Float32Array(2);
    mic['collectFrequencyFrame'](queue, () => {
      expect(queue.length).toBe(1);
      events.push('initialising');
    });
    expect(events).toEqual(['initialising']);
    expect(Array.from(test_util.requiredTestElement(queue, 1))).toEqual([-Infinity, 0]);
    expect(() => mic['flattenQueue']([])).toThrowError(TypeError);
    expect(() => mic['flattenQueue'](new Array<Float32Array>(1))).toThrowError(TypeError);
    expect(Array.from(mic['flattenQueue']([new Float32Array([2]), new Float32Array([3])]))).toEqual([2, 3]);
    const track = jasmine.createSpyObj<MediaStreamTrack>('first track', ['stop']);
    const later = jasmine.createSpyObj<MediaStreamTrack>('later track', ['stop']);
    track.stop.and.callFake(() => {events.push('stop');});
    const stream = jasmine.createSpyObj<MediaStream>('stream', ['getTracks']);
    stream.getTracks.and.callFake(() => {events.push('tracks'); return [track, later];});
    const context = jasmine.createSpyObj<AudioContext>('context', ['close']);
    context.close.and.callFake(async () => {events.push('close');});
    mic['stream'] = stream;
    mic['audioContext'] = context;
    mic.stop();
    mic.stop();
    expect(events).toEqual(['initialising', 'disconnect', 'close', 'tracks', 'tracks', 'stop']);
    expect(later.stop).not.toHaveBeenCalled();
    expect(await mic.next()).toEqual({value: null, done: true});
  });

  it('keeps the browser rejection message property and its native null error', async () => {
    const descriptor = Object.getOwnPropertyDescriptor(globalThis, 'navigator') ?? null;
    const mediaDevices = jasmine.createSpyObj<MediaDevices>('devices', ['getUserMedia']);
    const navigatorFixture = {mediaDevices};
    Object.defineProperty(globalThis, 'navigator', {value: navigatorFixture, configurable: true});
    try {
      spyOn(env(), 'get').withArgs('IS_BROWSER').and.returnValue(true);
      mediaDevices.getUserMedia.and.rejectWith('denied');
      expect(await fixtureChecks.rejectedErrorMessage(MicrophoneIterator.create())).toBe('Error thrown while initializing video stream: undefined');
      mediaDevices.getUserMedia.and.rejectWith(null);
      expect((await fixtureChecks.rejectedError(MicrophoneIterator.create())) instanceof TypeError).toBeTrue();
      expect(mediaDevices.getUserMedia.calls.count()).toBe(2);
    } finally {
      if (descriptor == null) {Reflect.deleteProperty(globalThis, 'navigator');}
      else {Object.defineProperty(globalThis, 'navigator', descriptor);}
    }
  });
});
