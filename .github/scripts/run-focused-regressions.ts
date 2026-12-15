import assert from 'node:assert/strict';
import {execFileSync, spawnSync} from 'node:child_process';
import {existsSync, rmSync, writeFileSync} from 'node:fs';
import path from 'node:path';
import ts from 'typescript';

const groups: string[][] = [
  ['tfjs-data/src/util/deep_map_test.ts'],
  ['tfjs-layers/src/layers/recurrent_test.ts', 'tfjs-layers/src/engine/topology_test.ts'],
  ['tfjs-layers/src/engine/training_test.ts', 'tfjs-layers/src/engine/training_utils_test.ts',
    'tfjs-layers/src/engine/loss_weights_test.ts', 'tfjs-layers/src/base_callbacks_test.ts',
    'tfjs-layers/src/callbacks_test.ts'],
  ['tfjs-layers/src/models_test.ts', 'tfjs-layers/src/layers/nlp/modeling/cached_multihead_attention_test.ts',
    'tfjs-layers/src/layers/nlp/modeling/transformer_decoder_test.ts',
    'tfjs-layers/src/layers/nlp/modeling/position_embedding_test.ts',
    'tfjs-layers/src/layers/preprocessing/category_encoding_test.ts',
    'tfjs-layers/src/layers/preprocessing/preprocessing_utils_test.ts'],
  ['tfjs-converter/src/executor/graph_model_test.ts',
    'tfjs-converter/src/executor/graph_executor_test.ts'],
  ['tfjs-core/src/io/io_utils_test.ts', 'tfjs-core/src/backends/backend_test.ts',
    'tfjs-core/src/kernel_contract_remediation_test.ts',
    'tfjs-core/src/ops/bincount_test.ts', 'tfjs-core/src/ops/dense_bincount_test.ts'],
  ['scripts/release-inputs_test.ts']
];
const config = '.ci-focused-tsconfig.json';
const build = '.ci-focused-build';
const bootstrap = ['tfjs-backend-cpu/src/index.ts', 'tfjs-core/src/register_all_gradients.ts',
  'tfjs-core/src/public/chained_ops/register_all_chained_ops.ts',
  'tfjs-core/src/jasmine_util.ts'];
const root = ts.readConfigFile('tsconfig.json', ts.sys.readFile);
if (root.error) throw new Error('Cannot read root aliases');
const paths: Record<string, string[]> = root.config.compilerOptions.paths;
const runtimePaths = Object.fromEntries(Object.entries(paths).map(([key, values]) =>
  [key, values.map(value => value.replace(/\.ts$/, '.js'))]));
assert.equal(execFileSync('git', ['rev-parse', 'HEAD'], {encoding: 'utf8'}).trim(), process.env.GITHUB_SHA);
assert(!existsSync(config) && !existsSync(build), 'Unexpected existing focused test build');
const failed: string[] = [];
try {
  for (const specs of groups) {
    for (const spec of specs) {
      execFileSync('git', ['ls-files', '--error-unmatch', '--', spec], {stdio: 'inherit'});
    }
    const converter = specs.some(spec => spec.startsWith('tfjs-converter/'));
    const files = converter ? [...specs, ...bootstrap, 'tfjs-converter/src/flags.ts'] :
        [...specs, ...bootstrap];
    writeFileSync(config, JSON.stringify({extends: './tsconfig.json', files,
      include: [], exclude: [], compilerOptions: {rootDir: '.', outDir: './' + build,
        noEmitOnError: true, noEmit: false, incremental: false,
        types: ['node', 'jasmine', 'offscreencanvas', 'dom-webcodecs', '@webgpu/types']}}));
    console.log('::group::Compile ' + specs.join(', '));
    const compiled = spawnSync('bun', ['node_modules/typescript/bin/tsc', '--project', config, '--pretty', 'false'],
      {stdio: 'inherit'});
    console.log('::endgroup::');
    if (compiled.status !== 0) {
      failed.push(...specs.map(spec => spec + ' (compile failed; not executed)'));
      rmSync(build, {recursive: true, force: true});
      continue;
    }
    const runtime = path.join(build, 'tsconfig.json');
    writeFileSync(runtime, JSON.stringify({compilerOptions: {baseUrl: '.', paths: runtimePaths}}));
    for (const spec of specs) {
      const emitted = spec.replace(/\.ts$/, '.js');
      assert(existsSync(path.join(build, emitted)), 'Missing emitted spec ' + spec);
      const entry = path.join(build, 'ci-cpu-regression-entry.ts');
      writeFileSync(entry, [
        "import './tfjs-backend-cpu/src/index.js';",
        "import './tfjs-core/src/register_all_gradients.js';",
        "import './tfjs-core/src/public/chained_ops/register_all_chained_ops.js';",
        "import {setTestEnvs} from './tfjs-core/src/jasmine_util.js';",
        "setTestEnvs([{name:'cpu',backendName:'cpu',isDataSync:true}]);",
        ...(converter ? ["await import('./tfjs-converter/src/flags.js');"] : []),
        "await import('./" + emitted + "');"
      ].join('\n'));
      console.log('::group::' + spec);
      const result = spawnSync('bun', ['--tsconfig-override', runtime,
        'node_modules/jasmine/bin/jasmine.js', entry], {stdio: 'inherit'});
      if (result.status !== 0) {
        failed.push(spec);
        console.log('FAILED: ' + spec);
      } else {
        console.log('PASSED: ' + spec);
      }
      console.log('::endgroup::');
    }
    rmSync(build, {recursive: true, force: true});
  }
} finally {
  rmSync(config, {force: true});
  rmSync(build, {recursive: true, force: true});
}
assert.equal(execFileSync('git', ['status', '--porcelain', '--untracked-files=no'],
  {encoding: 'utf8'}).trim(), '', 'Tracked candidate files changed');
if (failed.length > 0) {
  console.error('Failed or unexecuted suites:\n' + failed.join('\n'));
  process.exitCode = 1;
}
