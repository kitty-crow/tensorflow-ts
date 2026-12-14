#!/usr/bin/env node
/**
 * @license
 * Copyright 2020 Google LLC. All Rights Reserved.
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

import {findPackagesWithDiff, allPackages} from './find_packages_with_diff.js';
import {generateCloudbuild} from './generate_cloudbuild';
import {ArgumentParser} from 'argparse';

import * as fs from 'fs';
import {parseReleaseArguments, requireString} from './release-inputs';

const parser = new ArgumentParser({
  description: 'Generate a cloudbuild file to test packages. When run' +
      ' with no arguments, tests packages affected by the current' +
      ' changes.'
});

parser.addArgument('packages', {
  type: String,
  nargs: '*',
  help: 'packages to consider as having changed',
});

parser.addArgument(['-o', '--output'], {
  type: String,
  nargs: '?',
  defaultValue: 'cloudbuild_generated.yml',
});

const raw = parseReleaseArguments(parser, 'cloudbuild arguments');
const args = {packages: raw.strings('packages', 'packages'), output: raw.string('output', 'output')};

function selectPackages(explicit: string[], nightly: boolean): string[] {
  if (explicit.length > 0) {
    return explicit;
  }
  if (nightly) {
    return allPackages;
  }
  return findPackagesWithDiff();
}

const nightly = Boolean(process.env['NIGHTLY'] ?? '');
const packages = selectPackages(args.packages, nightly);

const cloudbuild = generateCloudbuild(packages, nightly);
// The repository uses js-yaml 3.x, whereas its declaration package describes
// 4.x. Preserve the original safe serializer rather than allowing JS tags.
interface SafeYamlRuntime {
  safeDump(value: ReturnType<typeof generateCloudbuild>): string;
}

function isSafeYamlRuntime(value: {}): value is SafeYamlRuntime {
  if (value == null || typeof value !== 'object') {
    return false;
  }
  // CG305: The installed CommonJS serializer's export is checked before use.
  //@cg-expect-error
  const safeDump: {}|null = Reflect.get(value, 'safeDump') ?? null;
  return typeof safeDump === 'function';
}

// CG305: js-yaml 3's native CommonJS export is checked against the actual serializer API.
//@cg-expect-error
const yamlRuntime: {} = require('js-yaml');
if (!isSafeYamlRuntime(yamlRuntime)) {
  throw new Error('js-yaml 3.x safeDump is required');
}
const output = requireString(yamlRuntime.safeDump(cloudbuild), 'Cloud Build YAML');
fs.writeFileSync(args.output, output);
