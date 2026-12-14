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

import '@tensorflow/tfjs-backend-cpu';
// tslint:disable:no-require-imports

const workerTestNode = `
// Web worker scripts in node live relative to the CWD, not to the dir of the
// file that spawned them.
const tf = require('@tensorflow/tfjs-core');
require('@tensorflow/tfjs-backend-cpu');
const {parentPort} = require('worker_threads');

let a = tf.tensor1d([1, 2, 3]);
const b = tf.tensor1d([3, 2, 1]);
a = tf.add(a, b);
parentPort.postMessage({data: a.dataSync()});
`;

describe('computation in worker (node env)', () => {
  it('tensor in worker', async () => {
    // CG305: Lazy Node-only builtin import has the worker_threads declaration and is exercised by this test.
    //@cg-expect-error
    const {Worker}: typeof import('worker_threads') = require('worker_threads');
    const worker = new Worker(workerTestNode, {eval: true});
    try {
      const data = await new Promise<Float32Array>((resolve, reject) => {
        worker.once('message', (msg: {data: Float32Array}) => resolve(msg.data));
        worker.once('error', reject);
      });
      expect(Array.from(data)).toEqual([4, 4, 4]);
    } finally {
      await worker.terminate();
    }
  });
});
