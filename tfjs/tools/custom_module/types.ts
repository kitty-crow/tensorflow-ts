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

export enum SupportedBackends {
  cpu = 'cpu',
  webgl = 'webgl',
  wasm = 'wasm'
}
export type SupportedBackend = keyof typeof SupportedBackends;

/** The render stage requires complete lists and an explicit gradient policy. */
export interface CustomModuleRenderConfig {
  models: string[];
  backends: string[];
  forwardModeOnly: boolean;
  kernels: string[];
}

/** Normalized configuration consumed by the CLI's module provider. */
export interface ResolvedCustomTFJSBundleConfig extends CustomModuleRenderConfig {
  entries: string[];
  backends: SupportedBackend[];
  outputPath: string;
  moduleOptions: {}|null;
  normalizedOutputPath: string;
}

/** Input configurations can omit the fields populated by normalization. */
export interface CustomTFJSBundleConfig extends Partial<Omit<ResolvedCustomTFJSBundleConfig,
    'outputPath'|'moduleOptions'>> {
  outputPath: string;
  moduleOptions: {}|null;
}

// Interface for an object that can provide functionality to generate
// imports for module in that build environment (e.g. OSS vs g3).
export interface ImportProvider {
  importCoreStr: (forwardModeOnly: boolean) => string;
  importOpForConverterStr: (opSymbol: string) => string;
  renderConverterImports:
      (namespace: string, opSymbols: string[]) => string;
  importConverterStr: () => string;
  importBackendStr: (backendPkg: string) => string;
  importKernelStr: (kernelName: string, backend: string) => {
    importPath: string, importStatement: string, kernelConfigId: string
  };
  importGradientConfigStr: (kernelName: string) => {
    importPath: string, importStatement: string, gradConfigId: string
  };
  validateImportPath: (importPath: string) => boolean;
}

// An object that can output a custom model given a config
export interface ModuleProvider {
  produceCustomTFJSModule: (config: ResolvedCustomTFJSBundleConfig) => void;
}

export interface CustomModuleFiles {
  core: string;
  tfjs: string;
}
