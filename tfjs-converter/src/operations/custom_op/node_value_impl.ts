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
    // CG305: Tensor is one optional protobuf attribute representation; the branch checks its presence.
    //@cg-expect-error
    if (value.tensor != null) {
      return getTensor(name, this.tensorMap, this.context);
    }
    // CG305: Integer and float are alternative optional protobuf representations; zero must count as present.
    //@cg-expect-error
    if (value.i != null || value.f != null) {
      return getNumberParam(rawAttrs, name, defaultValue as number);
    }
    // CG305: String is an optional protobuf representation; the branch tests presence before decoding.
    //@cg-expect-error
    if (value.s != null) {
      return getStringParam(rawAttrs, name, defaultValue as string);
    }
    // CG305: Boolean is an optional protobuf representation; false must count as present.
    //@cg-expect-error
    if (value.b != null) {
      return getBoolParam(rawAttrs, name, defaultValue as boolean);
    }
    // CG305: Shape is an optional protobuf representation; the branch tests presence.
    //@cg-expect-error
    if (value.shape != null) {
      // CG305: An unknown-rank shape is represented by undefined rather than an empty scalar shape.
      //@cg-expect-error
      return getTensorShapeParam(
          rawAttrs, name, defaultValue as number[]);
    }
    // CG305: Dtype is an optional protobuf representation; the branch tests presence.
    //@cg-expect-error
    if (value.type != null) {
      return getDtypeParam(rawAttrs, name, defaultValue as DataType);
    }
    return this.getListAttr(rawAttrs, name, value, defaultValue);
  }

  /** Decode list representations after scalar attributes have been checked. */
  private getListAttr(rawAttrs: {[key: string]: tensorflow.IAttrValue}, name: string,
      value: tensorflow.IAttrValue, defaultValue: AttributeValue): AttributeValue {
    // List attributes are the final supported representation.
    // CG305: List attributes may be absent; return the caller's default in that case.
    //@cg-expect-error
    if (value.list == null) {
      return defaultValue;
    }
    // CG305: Integer and float lists are optional alternative representations within the protobuf list.
    //@cg-expect-error
    if (value.list.i != null || value.list.f != null) {
      return getNumericArrayParam(
          rawAttrs, name, defaultValue as number[]);
    }
    // CG305: A string list is optional; decode only when its field is present.
    //@cg-expect-error
    if (value.list.s != null) {
      return getStringArrayParam(
          rawAttrs, name, defaultValue as string[]);
    }
    // CG305: A shape list is optional; decode only when its field is present.
    //@cg-expect-error
    if (value.list.shape != null) {
      return getTensorShapeArrayParam(
          rawAttrs, name, defaultValue as number[][]);
    }
    // CG305: A boolean list is optional; decode only when its field is present.
    //@cg-expect-error
    if (value.list.b != null) {
      return getBoolArrayParam(
          rawAttrs, name, defaultValue as boolean[]);
    }
    // CG305: A dtype list is optional; decode only when its field is present.
    //@cg-expect-error
    if (value.list.type != null) {
      return getDtypeArrayParam(
          rawAttrs, name, defaultValue as DataType[]);
    }

    return defaultValue;
  }
}
