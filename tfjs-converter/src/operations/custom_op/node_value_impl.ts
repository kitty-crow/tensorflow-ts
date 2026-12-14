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

import {DataType, Tensor, util} from '@tensorflow/tfjs-core';
import * as tensorflow from '../../data/compiled_api';

import {setGraphEntry} from '../../data/graph_entries';
import {NamedTensorsMap} from '../../data/types';
import {ExecutionContext} from '../../executor/execution_context';
import {getTensor} from '../executors/utils';
import {getBoolArrayParam, getBoolParam, getDtypeArrayParam, getDtypeParam, getNumberParam, getNumericArrayParam, getStringArrayParam, getStringParam, getTensorShapeArrayParam, getTensorShapeParam} from '../operation_mapper';
import {GraphNode, Node, AttributeValue} from '../types';

/**
 * Helper class for lookup inputs and params for nodes in the model graph.
 */
export class NodeValueImpl implements GraphNode {
  public readonly inputs: Tensor[] = [];
  public readonly attrs: {[key: string]: AttributeValue} = {};
  constructor(
      node: Node, private tensorMap: NamedTensorsMap,
      private context: ExecutionContext) {
    this.inputs = node.inputNames.map(name => this.getInput(name));
    const rawAttrs = node.rawAttrs ?? null;
    if (rawAttrs != null) {
      this.attrs = Object.keys(rawAttrs)
                       .reduce((attrs: {[key: string]: AttributeValue}, key) => {
                         setGraphEntry(attrs, key, this.getAttr(rawAttrs, key));
                         return attrs;
                       }, {});
    }
  }

  /**
   * Return the value of the attribute or input param.
   * @param name String: name of attribute or input param.
   */
  private getInput(name: string): Tensor {
    return getTensor(name, this.tensorMap, this.context);
  }

  /**
   * Return the value of the attribute or input param.
   * @param name String: name of attribute or input param.
   */
  private getAttr(
      rawAttrs: {[key: string]: tensorflow.IAttrValue}, name: string,
      // CG305: A raw attribute may have no caller-supplied default; preserve absent-value fallback.
      //@cg-expect-error
      defaultValue?: AttributeValue): AttributeValue {
    const value = util.requiredProperty(rawAttrs, name,
        () => new Error(`Missing raw attribute '${name}'.`));
    if ((value.tensor ?? null) != null) {
      return getTensor(name, this.tensorMap, this.context);
    }
    if ((value.i ?? null) != null || (value.f ?? null) != null) {
      return getNumberParam(rawAttrs, name, defaultValue as number);
    }
    if ((value.s ?? null) != null) {
      return getStringParam(rawAttrs, name, defaultValue as string);
    }
    if ((value.b ?? null) != null) {
      return getBoolParam(rawAttrs, name, defaultValue as boolean);
    }
    if ((value.shape ?? null) != null) {
      // CG305: An unknown-rank shape is represented by undefined rather than an empty scalar shape.
      //@cg-expect-error
      return getTensorShapeParam(
          rawAttrs, name, defaultValue as number[]);
    }
    if ((value.type ?? null) != null) {
      return getDtypeParam(rawAttrs, name, defaultValue as DataType);
    }
    return this.getListAttr(rawAttrs, name, value, defaultValue);
  }

  /** Decode list representations after scalar attributes have been checked. */
  private getListAttr(rawAttrs: {[key: string]: tensorflow.IAttrValue}, name: string,
      value: tensorflow.IAttrValue, defaultValue: AttributeValue): AttributeValue {
    // List attributes are the final supported representation.
    if ((value.list ?? null) == null) {
      return defaultValue;
    }
    if ((util.requiredProperty(value, 'list', () => new TypeError('Missing list attribute.')).i ?? null) != null || (util.requiredProperty(value, 'list', () => new TypeError('Missing list attribute.')).f ?? null) != null) {
      return getNumericArrayParam(
          rawAttrs, name, defaultValue as number[]);
    }
    if ((util.requiredProperty(value, 'list', () => new TypeError('Missing list attribute.')).s ?? null) != null) {
      return getStringArrayParam(
          rawAttrs, name, defaultValue as string[]);
    }
    if ((util.requiredProperty(value, 'list', () => new TypeError('Missing list attribute.')).shape ?? null) != null) {
      return getTensorShapeArrayParam(
          rawAttrs, name, defaultValue as number[][]);
    }
    if ((util.requiredProperty(value, 'list', () => new TypeError('Missing list attribute.')).b ?? null) != null) {
      return getBoolArrayParam(
          rawAttrs, name, defaultValue as boolean[]);
    }
    if ((util.requiredProperty(value, 'list', () => new TypeError('Missing list attribute.')).type ?? null) != null) {
      return getDtypeArrayParam(
          rawAttrs, name, defaultValue as DataType[]);
    }

    return defaultValue;
  }
}
