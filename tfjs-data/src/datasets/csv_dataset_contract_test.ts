/**
 * @license
 * Copyright 2018 Google LLC. All Rights Reserved.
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
 *
 * =============================================================================
 */

import {test_util} from '@tensorflow/tfjs-core';
import {FileDataSource} from '../sources/file_data_source';
import {CSVDataset} from './csv_dataset';

// Exercise the full CSV decoding fixtures in isolated validation as well.
import './csv_dataset_test';

function source(text: string): FileDataSource {
  return new FileDataSource(new TextEncoder().encode(text), {chunkSize: 7});
}

describe('CSV column dictionary contracts', () => {
  it('retains special keys, ordinary keys, zero and missing values', async () => {
    const dataset = new CSVDataset(source('__proto__,constructor,ordinary\n0,2,'));
    expect(await dataset.columnNames()).toEqual(['__proto__', 'constructor', 'ordinary']);
    const row = dataset.makeDataElement('0,2,');
    if (typeof row !== 'object' || row === null) {
      throw new Error('Expected a CSV row dictionary.');
    }
    expect(Object.keys(row)).toEqual(['__proto__', 'constructor', 'ordinary']);
    expect(Reflect.getPrototypeOf(row)).toBe(Object.prototype);
    // CG305: The expected row deliberately contains an own undefined-valued field for the missing CSV value.
    //@cg-expect-error
    expect(row).toEqual({['__proto__']: 0, constructor: 2, ordinary: undefined});
  });

  it('retains default header, delimiter and missing-field behaviour', async () => {
    for (const config of [null, {}, {delimiter: ''}]) {
      const dataset = new CSVDataset(source('a,b\n1,'), config);
      expect(await dataset.columnNames()).toEqual(['a', 'b']);
      // CG305: The missing CSV field is expected to be an own property with an undefined value.
      //@cg-expect-error
      expect(dataset.makeDataElement('1,')).toEqual({a: 1, b: undefined});
    }
  });

  it('keeps explicit boolean, integer and default column conversions', async () => {
    const dataset = new CSVDataset(source('a,b,c\ntrue,2.9,'), {
      columnConfigs: {
        a: {dtype: 'bool'}, b: {dtype: 'int32'}, c: {default: 0}
      }
    });
    await dataset.columnNames();
    expect(dataset.makeDataElement('true,2.9,')).toEqual({a: 1, b: 2, c: 0});
  });

  it('reports repeated special column names in enumeration order', async () => {
    const dataset = new CSVDataset(source('__proto__,constructor,__proto__,constructor\n1,2,3,4'));
    expect(await test_util.rejectedErrorMessage(dataset.columnNames())).toBe(
        'Duplicate column names found: __proto__,constructor');
  });

  it('selects only configured own columns, including special label names', async () => {
    const dataset = new CSVDataset(source('__proto__,constructor,ordinary\n1,2,3'), {
      columnConfigs: {['__proto__']: {isLabel: true}, ordinary: {dtype: 'int32'}},
      configuredColumnsOnly: true
    });
    expect(await dataset.columnNames()).toEqual(['__proto__', 'ordinary']);
    expect(dataset.makeDataElement('1,2,3')).toEqual({
      xs: {ordinary: 3}, ys: {['__proto__']: 1}
    });
    expect(() => dataset.makeDataElement('1,2')).toThrowError(/Invalid row/);
  });
});
