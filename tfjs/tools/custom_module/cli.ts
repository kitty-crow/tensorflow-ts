#!/usr/bin/env node

/**
 * @license
 * Copyright 2020 Google Inc. All Rights Reserved.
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
 * Entry point for cli tool to build custom tfjs modules
 */
import * as fs from 'fs';
import * as path from 'path';
import * as yargs from 'yargs';

import {OP_SCOPE_SUFFIX} from '@tensorflow/tfjs-core';

import {bail} from './util';
import {CustomTFJSBundleConfig, ResolvedCustomTFJSBundleConfig, SupportedBackend, SupportedBackends, ModuleProvider} from './types';
import {getModuleProvider} from './esm_module_provider';

// Will be configured when loading the config file.
let moduleProvider: ModuleProvider;

const BASE_PATH = process.env.BASE_PATH || process.cwd();

const DEFAULT_CUSTOM_BUNDLE_ARGS: Partial<CustomTFJSBundleConfig> = {
  entries: [],
  models: [],
  kernels: [],
  forwardModeOnly: true,
  backends: ['cpu', 'webgl'],
  moduleOptions: {},
};

const argParser = yargs.options({
  config: {
    description: 'Path to custom module config file.',
    type: 'string',
    demandOption: true
  }
});

const args = argParser.argv;



function validateArgs(): ResolvedCustomTFJSBundleConfig {
  let configFilePath = args.config;
  if (configFilePath == null) {
    bail(`Error: no config file passed`);
  }

  configFilePath = path.resolve(BASE_PATH, configFilePath);

  if (!fs.existsSync(configFilePath)) {
    bail(`Error: config file does not exist at ${configFilePath}`);
  }
  let config: {}|null;
  try {
    // CG305: JSON.parse is an untyped boundary; the normalized config below validates required fields.
    //@cg-expect-error
    config = JSON.parse(fs.readFileSync(configFilePath, 'utf-8'));
  } catch (error) {
    bail(`Error could not read/parse JSON config file. \n ${error.message}`);
  }

  if (config == null || typeof config !== 'object' || Array.isArray(config)) {
    return bail('Error: config must be an object');
  }
  console.log(`Using custom module configuration from ${configFilePath}.`);

  const merged = Object.assign({}, DEFAULT_CUSTOM_BUNDLE_ARGS, config);
  const outputPath = readBundleField(merged, 'outputPath');
  if (typeof outputPath !== 'string') {
    return bail('Error: config must specify "outputPath" property');
  }
  const entries = readStringList(merged, 'entries');
  if (entries.length !== 0) {
    return bail('Error: config.entries not yet supported');
  }
  const backends: SupportedBackend[] = [];
  for (const requestedBackend of readStringList(merged, 'backends')) {
    if (!isSupportedBackend(requestedBackend)) {
      return bail(`Error: Unsupported backend specified '${requestedBackend}'`);
    }
    backends.push(requestedBackend);
  }
  const forwardModeOnly = readBundleField(merged, 'forwardModeOnly');
  if (typeof forwardModeOnly !== 'boolean') {
    return bail('Error: config.forwardModeOnly must be boolean');
  }
  const normalizePath = (p: string) => path.resolve(BASE_PATH, p);
  const finalConfig: ResolvedCustomTFJSBundleConfig = {
    ...merged,
    entries: entries.map(normalizePath),
    models: readStringList(merged, 'models').map(normalizePath),
    kernels: readStringList(merged, 'kernels'),
    backends, forwardModeOnly, outputPath,
    moduleOptions: readBundleField(merged, 'moduleOptions'),
    normalizedOutputPath: normalizePath(outputPath)
  };

  moduleProvider = getModuleProvider(finalConfig.moduleOptions);

  console.log('Final Configuration', finalConfig);

  return finalConfig;
}

/** The raw merged object is untrusted until its individual fields are checked. */
function readBundleField(config: object, key: string): {}|null {
  // CG305: Reflect.get returns a dynamic JSON field; callers validate its required type.
  //@cg-expect-error
  const value: {}|null = Reflect.get(config, key) ?? null;
  return value;
}

function readStringList(config: object, key: string): string[] {
  const raw = readBundleField(config, key);
  if (!Array.isArray(raw)) {
    return bail(`Error: config.${key} must be an array of strings`);
  }
  const result: string[] = [];
  for (const entry of raw) {
    if (typeof entry !== 'string') {
      return bail(`Error: config.${key} must be an array of strings`);
    }
    result.push(entry);
  }
  return result;
}

function isSupportedBackend(value: string): value is SupportedBackend {
  return value === SupportedBackends.cpu || value === SupportedBackends.webgl ||
      value === SupportedBackends.wasm;
}

function getKernelNamesForConfig(config: ResolvedCustomTFJSBundleConfig) {
  // Later on this will do a union of kernels from entries, models and
  // kernels, (and kernels used by the converter itself) Currently we only
  // support directly listing kernels. remember that this also needs to handle
  // kernels used by gradients if forwardModeOnly is false.

  // Ops in core that are implemented as custom ops may appear in tf.profile
  // they will have __op as a suffix. These do not have corresponding backend
  // kernels so we need to filter them out.
  function isNotCustomOp(kernelName: string) {
    // opSuffix value is defined in tfjs-core/src/operation.ts
    // duplicating it here to avoid an export.
    return !kernelName.endsWith(OP_SCOPE_SUFFIX);
  }

  return config.kernels.filter(isNotCustomOp);
}

const customConfig = validateArgs();
const kernelsToInclude = getKernelNamesForConfig(customConfig);
customConfig.kernels = kernelsToInclude;
if (moduleProvider != null) {
  moduleProvider.produceCustomTFJSModule(customConfig);
} else {
  throw new Error('No module provider has been initialized.');
}
