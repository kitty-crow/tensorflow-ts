/**
 * @license
 * Copyright 2022 Google LLC. All Rights Reserved.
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

import * as commonjs_import from '@rollup/plugin-commonjs';
import resolve from '@rollup/plugin-node-resolve';
import * as sourcemaps_import from 'rollup-plugin-sourcemaps';
import {visualizer} from 'rollup-plugin-visualizer';
import {terser as terserPlugin} from 'rollup-plugin-terser';
import {downlevelToEs5Plugin} from './downlevel_to_es5_plugin';
type Plugin = ReturnType<typeof resolve>;

/** CommonJS builds export the factory directly; ESM namespace imports expose default. */
function isCommonjsFactory(value: object): value is typeof commonjs_import.default {
  return typeof value === 'function';
}
function isSourcemapsFactory(value: object): value is typeof sourcemaps_import.default {
  return typeof value === 'function';
}
const commonjs = isCommonjsFactory(commonjs_import) ?
    commonjs_import : commonjs_import.default;
const sourcemaps = isSourcemapsFactory(sourcemaps_import) ?
    sourcemaps_import : sourcemaps_import.default;

const preamble = `/**
 * @license
 * Copyright ${(new Date).getFullYear()} Google LLC. All Rights Reserved.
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
 */`;

export function makeRollupConfig({
  globals = {},
  external = [],
  leave_as_require = [],
  plugins = [],
  terser = false,
  es5 = false,
  // CG305: The visualiser is optional; omission must leave it disabled.
  //@cg-expect-error
  vis_filename,
}: {
  // CG305: Callers may omit globals, which defaults to an empty map.
  //@cg-expect-error
  globals?: {[name: string]: string},
  // CG305: Callers may omit external modules, which defaults to an empty list.
  //@cg-expect-error
  external?: string[],
  // CG305: Callers may omit require exclusions, which defaults to an empty list.
  //@cg-expect-error
  leave_as_require?: string[],
  // CG305: The plugin list is optional; the configuration supplies its default.
  //@cg-expect-error
  plugins?: Plugin[],
  // CG305: Callers may omit the terser switch, which defaults to false.
  //@cg-expect-error
  terser?: boolean,
  // CG305: Callers may omit the ES5 switch, which defaults to false.
  //@cg-expect-error
  es5?: boolean,
  // CG305: Callers may omit the visualiser output filename.
  //@cg-expect-error
  vis_filename?: string,
}) {
  const vis = vis_filename ? [visualizer({
    sourcemap: true,
    filename: vis_filename,
    template: 'sunburst',
  })] : [];

  // Without `compress: {typeofs: false}`, the terser plugin will turn
  // `typeof _scriptDir == "undefined"` into `_scriptDir === void 0` in minified
  // JS file which will cause "_scriptDir is undefined" error in web worker's
  // inline script.
  //
  // For more context, see tfjs-backend-wasm/scripts/patch-threaded-simd-module.js
  const useTerser = terser ? [
    terserPlugin({
      output: {preamble, comments: false},
      compress: {typeofs: false},
    })
  ] : [];

  const useEs5 = es5 ? [downlevelToEs5Plugin] : [];

  return {
    output: {
      banner: preamble,
      freeze: false, // For tests that spyOn imports
      extend: true, // For imports that extend the global 'tf' variable
      globals,
    },
    external,
    plugins: [
      resolve({browser: true}),
      commonjs({
        ignore: leave_as_require,
      }),
      sourcemaps(),
      ...plugins,
      ...useEs5,
      ...useTerser,
      ...vis,
    ],
    onwarn: function (warning: {code: string, message: string}) {
      if (warning.code === 'THIS_IS_UNDEFINED') {
        return;
      }
      console.warn(warning.message);
    }
  }
}
