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

// This test checks the metadata.json to make sure that only the kernels that
// we know we don't map to tfjs ops have empty entries in metadata
// kernel2op.json
describe('kernel2op metadata file', () => {
  it('has kernel2op.json', () => {
    expect(() => {
      // tslint:disable-next-line:no-require-imports
      // CG305: Require is an untyped JSON module boundary; existence is the assertion here.
      //@cg-expect-error
      const metadata: {} = require('tfjs-converter/metadata/kernel2op.json');
      expect(metadata).toBeDefined();
    }).not.toThrow();
  });

  it('only known unmapped kernel are unmmapped', () => {
    const knownUnmappedKernels = [
      'Const',
      'EmptyTensorList',
      'Enter',
      'Exit',
      'FakeQuantWithMinMaxVars',
      'Identity',
      'IdentityN',
      'If',
      'LoopCond',
      'Merge',
      'NextIteration',
      'Placeholder',
      'PlaceholderWithDefault',
      'Print',
      'Snapshot',
      'StatelessIf',
      'StatelessWhile',
      'StopGradient',
      'Switch',
      'TensorArrayCloseV3',
      'TensorArrayConcatV3',
      'TensorArrayGatherV3',
      'TensorArrayReadV3',
      'TensorArrayScatterV3',
      'TensorArraySizeV3',
      'TensorArraySplitV3',
      'TensorArrayV3',
      'TensorArrayWriteV3',
      'TensorListConcat',
      'TensorListConcatV2',
      'TensorListFromTensor',
      'TensorListGather',
      'TensorListGetItem',
      'TensorListLength',
      'TensorListPopBack',
      'TensorListPushBack',
      'TensorListReserve',
      'TensorListResize',
      'TensorListScatter',
      'TensorListScatterV2',
      'TensorListSetItem',
      'TensorListSplit',
      'TensorListStack',
      'While',
      'HashTable',
      'HashTableV2',
      'LookupTableImport',
      'LookupTableImportV2',
      'LookupTableFind',
      'LookupTableFindV2',
      'LookupTableSize',
      'LookupTableSizeV2',
      'InitializeTable',
      'InitializeTableV2',
    ];
    // tslint:disable-next-line:no-require-imports
    // CG305: Validate the untyped JSON module's structure and every mapping below.
    //@cg-expect-error
    const kernel2op: {} = require('tfjs-converter/metadata/kernel2op.json');
    if (kernel2op == null || typeof kernel2op !== 'object' || Array.isArray(kernel2op)) {
      throw new Error('Expected kernel-to-operation metadata object.');
    }
    // CG305: Object.entries on an externally loaded object returns untyped values; each mapping is checked below.
    //@cg-expect-error
    const mappings: Array<[string, {}|null]> = Object.entries(kernel2op);

    for (const [kernelName, mapping] of mappings) {
      if (!Array.isArray(mapping)) {
        throw new Error(`Expected operation list for kernel ${kernelName}.`);
      }
      const tfOps: Array<{}|null> = mapping;
      if (!tfOps.every(op => typeof op === 'string')) {
        throw new Error(`Expected string operations for kernel ${kernelName}.`);
      }
      if (knownUnmappedKernels.includes(kernelName)) {
        expect(tfOps.length)
            .toEqual(0, `Kernel "${kernelName}" is expected to be unmapped but
              instead maps to ${tfOps}`);
      } else {
        expect(tfOps.length)
            .toBeGreaterThan(
                0, `Kernel ${kernelName} is expected to be mapped to a list
                of tf ops`);
      }
    }
  });
});
