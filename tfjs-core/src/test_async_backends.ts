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
/**
 * This file tests that we don't have any dataSyncs in the unconstrainted tests
 * so that we can run backends that have async init and async data reads against
 * our exported test files.
 */

// Use require here to workaround this being a circular dependency.
// This should only be done in tests.
// tslint:disable-next-line: no-require-imports
// CG305: The CPU backend is loaded for side effects via CommonJS to avoid the circular test dependency.
//@cg-expect-error
require('@tensorflow/tfjs-backend-cpu');
import './index';
import './public/chained_ops/register_all_chained_ops';
import './register_all_gradients';
import {setTestEnvs} from './jasmine_util';
import {registerBackend, engine} from './globals';
import {KernelBackend} from './backends/backend';
import {getKernelsForBackend, registerKernel} from './kernel_registry';

// tslint:disable-next-line:no-require-imports
// CG305: Jasmine's CommonJS constructor is untyped at this runtime boundary.
//@cg-expect-error
const jasmine: new () => {loadConfig(config: {spec_files: string[]; random: boolean}): void; execute(): void} = require('jasmine');

// CG305: Re-throw the arbitrary rejection reason to fail the test runner.
//@cg-expect-error
process.on('unhandledRejection', e => {
  throw e;
});

class AsyncCPUBackend extends KernelBackend {}
const asyncBackend = new AsyncCPUBackend();

// backend is cast as any so that we can access methods through bracket
// notation.
const backend: KernelBackend = engine().findBackend('cpu');
function readBackendProperty(target: KernelBackend, name: string|symbol) {
  if (name === 'readSync') {
    throw new Error(
        `Found dataSync() in a unit test. This is disabled so unit tests ` +
        `can run in backends that only support async data. Please use ` +
        `.data() in unit tests or if you truly are testing dataSync(), ` +
        `constrain your test with SYNC_BACKEND_ENVS`);
  }
  // CG305: The proxy forwards arbitrary runtime property names to the underlying CPU backend.
  //@cg-expect-error
  const origSymbol: unknown = Reflect.get(backend, name);
  if (typeof origSymbol === 'function') {
    // tslint:disable-next-line:no-any
    // CG305: Forward the heterogeneous argument list of the dynamically selected backend method without coercion.
    //@cg-expect-error
    return (...args: unknown[]) => {
      // CG305: Invoke the original backend method with its receiver and arguments intact.
      //@cg-expect-error
      return origSymbol.apply(backend, args);
    };
  } else {
    return origSymbol;
  }
}
const proxyBackend = new Proxy(asyncBackend, {get: readBackendProperty});

const proxyBackendName = 'test-async-cpu';

// The registration is async on purpose, so we know our testing infra works
// with backends that have async init (e.g. WASM and WebGPU).
registerBackend(proxyBackendName, async () => proxyBackend);

// All the kernels are registered under the 'cpu' name, so we need to
// register them also under the proxy backend name.
const kernels = getKernelsForBackend('cpu');
// CG305: Kernel registrations may have no setup hook.
//@cg-expect-error
kernels.forEach(({kernelName, kernelFunc, setupFunc}) => {
  registerKernel(
      // CG305: Preserve the original optional kernel setup hook in the proxy registration.
      //@cg-expect-error
      {kernelName, backendName: proxyBackendName, kernelFunc, setupFunc});
});

setTestEnvs([{
  name: proxyBackendName,
  backendName: proxyBackendName,
  isDataSync: false,
}]);

const runner = new jasmine();

runner.loadConfig({spec_files: ['tfjs-core/src/**/**_test.js'], random: false});
runner.execute();
