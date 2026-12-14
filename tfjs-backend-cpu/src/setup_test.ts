/**
 * @license
 * Copyright 2023 Google LLC. All Rights Reserved.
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
// Register the backend.
import './index';
// tslint:disable-next-line: no-imports-from-dist
import '@tensorflow/tfjs-core/dist/public/chained_ops/register_all_chained_ops';
// tslint:disable-next-line: no-imports-from-dist
import '@tensorflow/tfjs-core/dist/register_all_gradients';

// tslint:disable-next-line: no-imports-from-dist
import {selectKarmaTestEnvs, setTestEnvs, setupTestFilters, TEST_ENVS, TestFilter} from '@tensorflow/tfjs-core/dist/jasmine_util';

setTestEnvs([{name: 'cpu', backendName: 'cpu', isDataSync: true}]);

const TEST_FILTERS: TestFilter[] = [];
const customInclude = (testName: string) => {
  return true;
};
setupTestFilters(TEST_FILTERS, customInclude);

// Allow flags to override test envs
declare let __karma__: {config: {args: string[]}};
const selectedEnvs = typeof __karma__ === 'undefined' ? null :
    selectKarmaTestEnvs(__karma__.config.args, TEST_ENVS, null);
if (selectedEnvs != null) {
  setTestEnvs(selectedEnvs);
}

// Import and run tests from cpu.
// tslint:disable-next-line:no-imports-from-dist
// tslint:disable-next-line:no-require-imports
// CG305: Side-effect-only require preserves test registration order.
//@cg-expect-error
require('./tests');
