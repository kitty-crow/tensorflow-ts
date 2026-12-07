import {execFileSync,spawnSync} from 'node:child_process';
import {writeFileSync,readFileSync,existsSync} from 'node:fs';
import path from 'node:path';
const specs = ["tfjs-backend-cpu/src/tensor_data_values_test.ts","tfjs-backend-webgl/src/packed_conv_column_test.ts","tfjs-backend-webgpu/src/flat_dispatch_program_test.ts","tfjs-converter/src/executor/graph_executor_test.ts","tfjs-converter/src/executor/tensor_array_test.ts","tfjs-converter/src/executor/tensor_list_test.ts","tfjs-converter/src/operations/custom_op/node_value_conditional_test.ts","tfjs-converter/src/operations/executors/hash_table_executor_test.ts","tfjs-core/src/io/composite_array_buffer_test.ts","tfjs-core/src/io/model_management_contract_test.ts","tfjs-core/src/kernel_contract_remediation_test.ts","tfjs-core/src/ops/image/transform_test.ts","tfjs-core/src/ops/shape_dimension_test.ts","tfjs-core/src/optimizers/adamax_optimizer_test.ts","tfjs-core/src/test_util_test.ts","tfjs-data/src/iterators/chained_iterator_contract_test.ts","tfjs-data/src/iterators/url_chunk_iterator_test.ts","tfjs-layers/src/engine/executor_test.ts","tfjs-layers/src/engine/training_conditional_test.ts","tfjs-layers/src/initializers_test.ts","tfjs-layers/src/layers/serialization_test.ts","tfjs-layers/src/layers/nlp/models/gpt2/gpt2_preprocessor_test.ts"];
const cpuSpecs = ["tfjs-core/src/optimizers/adamax_optimizer_test.ts","tfjs-converter/src/executor/graph_executor_test.ts","tfjs-core/src/ops/image/transform_test.ts","tfjs-layers/src/engine/executor_test.ts","tfjs-converter/src/operations/executors/hash_table_executor_test.ts","tfjs-core/src/test_util_test.ts","tfjs-layers/src/initializers_test.ts"];
const files = [...specs,'tfjs-backend-cpu/src/index.ts','tfjs-core/src/register_all_gradients.ts','tfjs-core/src/public/chained_ops/register_all_chained_ops.ts'];
for(const spec of specs) execFileSync('git',['ls-files','--error-unmatch','--',spec],{stdio:'inherit'});
const build = '.ci-test-build', config = '.ci-test-tsconfig.json';
if(existsSync(build)||existsSync(config)) throw Error('Unexpected existing build');
writeFileSync(config,JSON.stringify({extends:'./tsconfig.json',files,include:[],exclude:[],compilerOptions:{rootDir:'.',outDir:'./'+build,noEmitOnError:true,noEmit:false,incremental:false,types:['node','jasmine','offscreencanvas','dom-webcodecs','@webgpu/types']}}));
execFileSync('bun',['node_modules/typescript/bin/tsc','--project',config,'--pretty','false'],{stdio:'inherit'});
const ts = (await import('node:module')).createRequire(path.resolve('package.json'))('typescript');
const root=ts.readConfigFile('tsconfig.json',ts.sys.readFile);
if(root.error)throw Error('Cannot read root aliases');
const paths=Object.fromEntries(Object.entries(root.config.compilerOptions.paths).map(([key,values])=>[key,values.map(value=>value.replace(/\.ts$/,'.js'))]));
const runtime=path.join(build,'tsconfig.json');
writeFileSync(runtime,JSON.stringify({compilerOptions:{baseUrl:'.',paths}}));
let failed=0;
for(const spec of specs){
 const emitted=spec.replace(/\.ts$/,'.js');
 let entry=path.join(build,emitted);
 if(!existsSync(entry)) throw Error('Missing emitted spec '+spec);
 if(cpuSpecs.includes(spec)){
   entry=path.join(build,'ci-cpu-regression-entry.mjs');
   writeFileSync(entry,["import './tfjs-backend-cpu/src/index.js';","import './tfjs-core/src/register_all_gradients.js';","import './tfjs-core/src/public/chained_ops/register_all_chained_ops.js';","import {setTestEnvs} from './tfjs-core/src/jasmine_util.js';","setTestEnvs([{name:'cpu',backendName:'cpu',isDataSync:true}]);","await import('./"+emitted+"');"].join('\n'));
 }
 console.log('::group::'+spec);
 const r=spawnSync('bun',['--tsconfig-override',runtime,'node_modules/jasmine/bin/jasmine.js','--fail-fast',entry],{stdio:'inherit'});
 if(r.status!==0){failed++;console.log('FAILED: '+spec);}else console.log('PASSED: '+spec);
 console.log('::endgroup::');
}
if(execFileSync('git',['status','--porcelain','--untracked-files=no'],{encoding:'utf8'}).trim()) throw Error('Tracked candidate files changed');
if(failed)process.exitCode=1;
