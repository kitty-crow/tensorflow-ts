/**
 * @license
 * Copyright 2019 Google LLC. All Rights Reserved.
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
 * =============================================================================
 */

import {monitorPromisesProgress} from './progress';

describe('util.monitorPromisesProgress', () => {
  it('Default progress from 0 to 1', async () => {
    const expectFractions: number[] = [0.25, 0.50, 0.75, 1.00];
    const fractionList: number[] = [];
    const tasks = Array<number>(4).fill(0).map(() => {
      return Promise.resolve();
    });
    await monitorPromisesProgress(tasks, (progress: number) => {
      fractionList.push(parseFloat(progress.toFixed(2)));
    });
    expect(fractionList).toEqual(expectFractions);
  });

  it('Progress with pre-defined range', async () => {
    const startFraction = 0.2;
    const endFraction = 0.8;
    const expectFractions: number[] = [0.35, 0.50, 0.65, 0.80];
    const fractionList: number[] = [];
    const tasks = Array<number>(4).fill(0).map(() => {
      return Promise.resolve();
    });
    await monitorPromisesProgress(tasks, (progress: number) => {
      fractionList.push(parseFloat(progress.toFixed(2)));
    }, startFraction, endFraction);
    expect(fractionList).toEqual(expectFractions);
  });

  it('returns values in input order and reports completed tasks', async () => {
    const fractions: number[] = [];
    const values = await monitorPromisesProgress(
        [Promise.resolve(0), Promise.resolve(7)], progress => {fractions.push(progress);});
    expect(values).toEqual([0, 7]);
    expect(fractions).toEqual([0.5, 1]);
  });

  it('propagates task rejection without detaching a rejected monitor', async () => {
    const failure = new Error('task failed');
    // CG305: The asynchronous matcher checks the empty promise collection contract.
    //@cg-expect-error
    await expectAsync(monitorPromisesProgress(
        [Promise.reject(failure)], () => {})).toBeRejectedWith(failure);
  });

  it('propagates an exception from the progress callback', async () => {
    const failure = new Error('callback failed');
    // CG305: The asynchronous matcher checks numeric promise progress while permitting arbitrary rejections.
    //@cg-expect-error
    await expectAsync(monitorPromisesProgress(
        [Promise.resolve(1)], () => { throw failure; })).toBeRejectedWith(failure);
  });

  it('preserves null bounds as the default range', async () => {
    const fractions: number[] = [];
    const values = await monitorPromisesProgress(
        [Promise.resolve(4), Promise.resolve(9)],
        fraction => { fractions.push(fraction); }, null, null);
    expect(values).toEqual([4, 9]);
    expect(fractions).toEqual([0.5, 1]);
  });

  it('throws error when progress fraction is out of range', () => {
    expect(() => {
      const startFraction = -1;
      const endFraction = 1;
      const tasks = Array<number>(4).fill(0).map(() => {
        return Promise.resolve();
      });
      return monitorPromisesProgress(
          tasks, (progress: number) => {}, startFraction, endFraction);
    }).toThrowError();
  });

  it('throws error when startFraction more than endFraction', () => {
    expect(() => {
      const startFraction = 0.8;
      const endFraction = 0.2;
      const tasks = Array<number>(4).fill(0).map(() => {
        return Promise.resolve();
      });
      return monitorPromisesProgress(
          tasks, (progress: number) => {}, startFraction, endFraction);
    }).toThrowError();
  });

  it('throws error when promises is null', () => {
    // CG305: The null-input rejection test must construct a promise with no inferred resolved element type.
    //@cg-expect-error
    expect(() => {
      // CG305: Null input is deliberately supplied to exercise the invalid-promise-list contract.
      //@cg-expect-error
      return monitorPromisesProgress(null, (progress: number) => {});
    }).toThrowError();
  });

  it('throws error when promises is empty array', () => {
    // CG305: The empty-input promise test intentionally has no concrete element type.
    //@cg-expect-error
    expect(() => {
      // CG305: The empty promise list has no element type; preserve its validation contract.
      //@cg-expect-error
      return monitorPromisesProgress([], (progress: number) => {});
    }).toThrowError();
  });
});
