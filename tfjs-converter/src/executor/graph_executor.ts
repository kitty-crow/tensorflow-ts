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
 * =============================================================================
 */

import {DataType, env, keep, NamedTensorMap, Tensor, tidy, util} from '@tensorflow/tfjs-core';

import {ISignatureDef, ITensorInfo} from '../data/compiled_api';
import {copyGraphEntries, ownGraphEntry, setGraphEntry} from '../data/graph_entries';
import {NamedTensorsMap, TensorArrayMap, TensorInfo, TensorListMap} from '../data/types';
import {getNodeNameAndIndex, getParamValue, getTensor, getTensorsForCurrentContext, graphNodeName, parseNodeName} from '../operations/executors/utils';
import {executeOp} from '../operations/operation_executor';
import {Graph, Node} from '../operations/types';

import {ExecutionContext, ExecutionContextInfo} from './execution_context';
import {getExecutionSubgraph, getNodeLiveUntilMap, topologicalNodes, isControlFlow} from './model_analysis';
import {ResourceManager} from './resource_manager';
import {FunctionExecutor} from './types';

interface NodeWithContexts {
  contexts: ExecutionContextInfo[];
  node: Node;
}

/** Mutable worklist and tensor ownership for one control-flow execution. */
interface GraphWorklist {
  stack: NodeWithContexts[];
  context: ExecutionContext;
  tensorMap: NamedTensorsMap;
  added: {[key: string]: boolean};
  tensorsToKeep: Set<number>;
  outputNodeNameSet: Set<string>;
  intermediateTensorConsumerCount: Map<number, number>;
  usedNodes: Set<string>;
}

interface AsyncExecution {
  outputs: string[];
  isFunctionExecution: boolean;
  tensorArrayMap: TensorArrayMap;
  tensorListMap: TensorListMap;
}

/** Preserve the public metadata shape, including absent attributes. */
function nodeTensorInfo(node: Node): TensorInfo {
  const shape = ownGraphEntry(node.attrParams, 'shape');
  const dtype = ownGraphEntry(node.attrParams, 'dtype');
  return {
    name: node.name,
    // CG305: Input and output metadata retain an explicit undefined shape when the graph has no shape attribute.
    //@cg-expect-error
    shape: shape ? shape.value as number[] : undefined,
    // CG305: Input and output metadata retain an explicit undefined dtype when the graph has no dtype attribute.
    //@cg-expect-error
    dtype: dtype ? dtype.value as DataType : undefined
  };
}

export class GraphExecutor implements FunctionExecutor {
  private compiledMap = new Map<string, ReturnType<typeof this.compile>>();
  // CG305: The cache stores exact parser tuples whose output label can be absent.
  //@cg-expect-error
  private parseNodeNameCache = new Map<string, [string, number, string?]>();
  private _weightMap: NamedTensorsMap = {};
  private _weightIds: number[] = [];
  private _signature: ISignatureDef;
  private _inputs: Node[];
  private _outputs: Node[];
  private _initNodes: Node[];  // Internal init nodes to start initialization.
  private SEPARATOR = ',';
  private _functions: {[key: string]: Graph} = {};
  private _functionExecutorMap: {[key: string]: FunctionExecutor} = {};
  private _resourceManager: ResourceManager;
  private clonedTensorsMap: NamedTensorsMap;
  private keepIntermediateTensors = false;

  get weightIds(): number[] {
    // CG305: A root executor owns its weights; function executors can have an optional parent.
    //@cg-expect-error
    return this.parent ? this.parent.weightIds : this._weightIds;
  }

  get functionExecutorMap(): {[key: string]: FunctionExecutor} {
    // CG305: A root executor owns its function map; function executors delegate to an optional parent.
    //@cg-expect-error
    return this.parent ? this.parent.functionExecutorMap :
                         this._functionExecutorMap;
  }

  get weightMap(): NamedTensorsMap {
    // CG305: A root executor owns its weight map; function executors delegate to an optional parent.
    //@cg-expect-error
    return this.parent ? this.parent.weightMap : this._weightMap;
  }

  set weightMap(weightMap: NamedTensorsMap) {
    const weightIds = Object.values(weightMap).map(
        tensors => tensors.map(tensor => tensor.id));
    this._weightIds = [].concat(...weightIds);
    this._weightMap = weightMap;
  }

  /**
   * Set `ResourceManager` shared by executors of a model.
   * @param resourceManager: `ResourceManager` of the `GraphModel`.
   */
  set resourceManager(resourceManager: ResourceManager) {
    this._resourceManager = resourceManager;
  }

  get inputs(): TensorInfo[] {
    return this._inputs.map(nodeTensorInfo);
  }

  get outputs(): TensorInfo[] {
    return this._outputs.map(nodeTensorInfo);
  }

  get inputNodes(): string[] {
    return this._inputs.map(({signatureKey = '', name}) => signatureKey || name);
  }

  get outputNodes(): string[] {
    return this._outputs.map(({signatureKey = '', name, defaultOutput = 0}) => {
      const outputName = signatureKey || name;
      return defaultOutput ? `${outputName}:${defaultOutput}` : outputName;
    });
  }

  get functions(): {[key: string]: ISignatureDef} {
    return Object.entries(this._functions).reduce((map, [key, graph]) => {
      // CG305: A graph function may have no signature; its map entry preserves that absence.
      //@cg-expect-error
      setGraphEntry(map, key, graph.signature);
      return map;
    }, {} as {[key: string]: ISignatureDef});
  }

  /**
   *
   * @param graph Graph the model or function graph to be executed.
   * @param parent When building function exector you need to set the parent
   * executor. Since the weights and function executor maps are set at parant
   * level, that function executor can access the function maps and weight maps
   * through the parent.
   */
  // CG305: Root executors are constructed without a parent; function executors share their parent's resources.
  //@cg-expect-error
  constructor(private graph: Graph, private parent?: GraphExecutor) {
    this._outputs = graph.outputs;
    this._inputs = graph.inputs;
    // CG305: Graphs without initialization operations omit initNodes.
    //@cg-expect-error
    this._initNodes = graph.initNodes;
    // CG305: Graphs without exported signatures omit signature.
    //@cg-expect-error
    this._signature = graph.signature;
    // CG305: Graphs without function definitions omit the functions map.
    //@cg-expect-error
    this._functions = graph.functions;
    // create sub-graph executors
    // CG305: An absent function map is valid for graphs containing no functions.
    //@cg-expect-error
    if (graph.functions != null) {
      Object.entries(graph.functions).forEach(([name, functionGraph]) => {
        setGraphEntry(this._functionExecutorMap, name,
            new GraphExecutor(functionGraph, this));
      });
    }
  }

  /** Refresh the retention policy for each independent execution. */
  private refreshIntermediateTensorPolicy(): void {
    try {
      this.keepIntermediateTensors = env().getBool('KEEP_INTERMEDIATE_TENSORS');
    } catch (e) {
      this.keepIntermediateTensors = false;
      // CG305: JavaScript may throw non-Error values; the warning formatter handles arbitrary thrown values.
      //@cg-expect-error
      console.warn(util.describeError(e));
    }
  }

  /** Resolve the requested nodes identically for sync and control-flow execution. */
  private resolveExecutionNodes(names: string[], outputs: string[]) {
    const inputNodes = names.map(name => this.requireGraphNode(graphNodeName(name)));
    const outputNodeNames = outputs.map(graphNodeName);
    const outputNodeNameSet = new Set(outputNodeNames);
    const resolved = outputNodeNames.map(name => this.requireGraphNode(name));
    return {inputNodes, outputNodeNameSet,
      outputNodes: resolved.length === 0 ? this._outputs : resolved};
  }

  private getCompilationKey(inputs: Node[], outputs: Node[]): string {
    const sortedInputs = inputs.map(node => node.name).sort();
    const sortedOutputs = outputs.map(node => node.name).sort();
    return sortedInputs.join(this.SEPARATOR) + '--' +
        sortedOutputs.join(this.SEPARATOR);
  }

  /**
   * Compiles the inference graph and returns the minimal set of nodes that are
   * required for execution, in the correct execution order.
   * @returns {Object} compilation The compile result.
   * @returns {Node[]} compilation.orderedNodes Nodes in the correct execution
   *     order.
   * @returns {Map<string, Node[]>} compilation.nodeLiveUntilMap A map from node
   *     to disposable nodes after its execution. That is, for a node `x`,
   *     `nodeLiveUntilMap[x]` indicates all nodes whose intermediate
   *     tensors should be disposed after `x` is executed.
   */
  private compile(inputs: NamedTensorMap, outputs: Node[]):
      {orderedNodes: Node[], nodeLiveUntilMap: Map<string, Node[]>} {
    const executionInfo =
        getExecutionSubgraph(inputs, outputs, this.weightMap, this._initNodes);
    const {missingInputs, dynamicNode, syncInputs} = executionInfo;
    if (dynamicNode != null) {
      throw new Error(
          `This execution contains the node '${dynamicNode.name}', which has ` +
          `the dynamic op '${dynamicNode.op}'. Please use ` +
          `model.executeAsync() instead. Alternatively, to avoid the ` +
          `dynamic ops, specify the inputs [${syncInputs}]`);
    }

    if (missingInputs.length > 0) {
      const outNames = outputs.map(n => n.name);
      const inNames = Object.keys(inputs);
      throw new Error(
          `Cannot compute the outputs [${outNames}] from the provided inputs ` +
          `[${inNames}]. Missing the following inputs: [${missingInputs}]`);
    }

    const orderedNodes = topologicalNodes(this.graph, executionInfo);
    const nodeLiveUntilMap = getNodeLiveUntilMap(orderedNodes);
    return {orderedNodes, nodeLiveUntilMap};
  }

  /** Collect every supplied output slot before merging feeds with weights. */
  private createExecutionTensorMap(
      inputs: NamedTensorMap, context: ExecutionContext|null,
      cloneInputs: boolean): NamedTensorsMap {
    const tensorsMap = copyGraphEntries(this.weightMap);
    const feeds = new Map<string, Tensor[]>();
    for (const [name, input] of Object.entries(inputs)) {
      // CG305: Feed indexing consumes the parsed name and index even when its output label is absent.
      //@cg-expect-error
      const [nodeName, index] = parseNodeName(name, context);
      const tensors = feeds.get(nodeName) ?? [];
      tensors[index] = input;
      feeds.set(nodeName, tensors);
    }
    for (const [nodeName, tensors] of feeds) {
      setGraphEntry(tensorsMap, nodeName, tensors);
      if (cloneInputs) {
        setGraphEntry(this.clonedTensorsMap, nodeName, this.cloneTensorList(tensors));
      }
    }
    return tensorsMap;
  }

  private cloneAndKeepTensor(tensor: Tensor) {
    if (tensor == null) {
      return null;
    }
    const clone = tensor.clone();
    // Keep the clone because`model.execute()` may be called within
    // a `tidy()`, but the user may inspect these tensors after the
    // tidy.
    keep(clone);
    return clone;
  }

  private cloneTensorList(tensors: Tensor[]) {
    if (!tensors) {
      return null;
    }
    const clonedTensor = tensors.map(tensor => {
      return this.cloneAndKeepTensor(tensor);
    });
    return clonedTensor;
  }

  private cloneTensorMap(tensorsMap: NamedTensorsMap): NamedTensorsMap {
    return Object.fromEntries(
        Object.entries(tensorsMap).map(([name, tensorsList]) => {
          return [name, this.cloneTensorList(tensorsList)];
        }));
  }

  /**
   * Executes the inference for given input tensors.
   * @param inputs Tensor map for the model inputs, keyed by the input node
   * names.
   * @param outputs Optional. output node name from the Tensorflow model, if
   * no outputs are specified, the default outputs of the model would be used.
   * You can inspect intermediate nodes of the model by adding them to the
   * outputs array.
   */
  // CG305: Omitted outputs select the graph's default outputs, as documented by execute.
  //@cg-expect-error
  execute(inputs: NamedTensorMap, outputs?: string[]): Tensor[] {
    // Dispose any tensors from a prior run to avoid leaking them.
    this.disposeIntermediateTensors();
    inputs = this.mapInputs(inputs);
    const names = Object.keys(inputs).sort();
    this.checkInputs(inputs);
    this.checkInputShapeAndType(inputs);
    outputs = this.mapOutputs(outputs);
    this.checkOutputs(outputs);
    const {inputNodes, outputNodes, outputNodeNameSet} =
        this.resolveExecutionNodes(names, outputs);

    const compilationKey = this.getCompilationKey(inputNodes, outputNodes);

    // Do nothing if the compiled graph cache contains the input.
    let compilation = this.compiledMap.get(compilationKey) ?? null;
    if (compilation == null) {
      compilation = this.compile(inputs, outputNodes);
      this.compiledMap.set(compilationKey, compilation);
    }

    this.refreshIntermediateTensorPolicy();
    const tensorArrayMap: TensorArrayMap = {};
    const tensorListMap: TensorListMap = {};

    return tidy(() => {
      const context = new ExecutionContext(
          this.weightMap, tensorArrayMap, tensorListMap,
          // CG305: The parse-name cache retains tuples with an optional output label.
          //@cg-expect-error
          this.functionExecutorMap, this.parseNodeNameCache);
      if (this.keepIntermediateTensors) {
        this.clonedTensorsMap = this.cloneTensorMap(this.weightMap);
      }
      const tensorsMap = this.createExecutionTensorMap(
          inputs, context, this.keepIntermediateTensors);

      const tensorsToKeep = this.getFrozenTensorIds(tensorsMap);
      const {orderedNodes, nodeLiveUntilMap} = compilation;
      for (const node of orderedNodes) {
        if (ownGraphEntry(tensorsMap, node.name) != null) {
          continue;
        }
        const tensors =
            executeOp(node, tensorsMap, context, this._resourceManager) as
            Tensor[];
        if (util.isPromise(tensors)) {
          throw new Error(
              `The execution of the op '${node.op}' returned a promise. ` +
              `Please use model.executeAsync() instead.`);
        }
        setGraphEntry(tensorsMap, node.name, tensors);
        if (this.keepIntermediateTensors) {
          setGraphEntry(this.clonedTensorsMap, node.name, this.cloneTensorList(tensors));
        }
        checkLiveTensorDisposal(
            node, tensorsMap, context, tensorsToKeep, outputNodeNameSet,
            nodeLiveUntilMap.get(node.name) ?? null);
      }

      // dispose the context for the root executor
      // CG305: Only root execution disposes the context; function executors have a parent.
      //@cg-expect-error
      if (this.parent == null) {
        context.dispose(tensorsToKeep);
      }

      return outputs.map(name => getTensor(name, tensorsMap, context));
    });
  }

  private getFrozenTensorIds(tensorMap: NamedTensorsMap): Set<number> {
    const ids: number[] = [];
    return new Set(ids.concat(...Object.values(tensorMap)
        .map(tensors => tensors.map(tensor => tensor.id))));
  }



  /**
   * Executes the inference for given input tensors in Async fashion.
   * @param inputs Tensor map for the model inputs, keyed by the input node
   * names.
   * @param outputs output node name from the Tensorflow model, if no outputs
   * are specified, the default outputs of the model would be used. You can
   * inspect intermediate nodes of the model by adding them to the outputs
   * array.
   */
  // CG305: Omitted async outputs select the graph's default outputs.
  //@cg-expect-error
  async executeAsync(inputs: NamedTensorMap, outputs?: string[]):
      Promise<Tensor[]> {
    return this._executeAsync(inputs, {
      // CG305: Omitted output names are forwarded unchanged into async execution.
      //@cg-expect-error
      outputs, isFunctionExecution: false, tensorArrayMap: {}, tensorListMap: {}
    });
  }

  disposeIntermediateTensors() {
    if (!this.clonedTensorsMap) {
      return;
    }
    Object.values(this.clonedTensorsMap).forEach(tensorsList => {
      for (const tensor of tensorsList) {
        if (tensor && !tensor.isDisposed) {
          tensor.dispose();
        }
      }
    });

    this.clonedTensorsMap = null;
  }

  getIntermediateTensors(): NamedTensorsMap {
    return this.clonedTensorsMap;
  }

  /**
   * Executes the inference for given input tensors in Async fashion.
   * @param inputs Tensor map for the model inputs, keyed by the input node
   * names.
   * @param outputs Optional. output node name from the Tensorflow model,
   * if no outputs are specified, the default outputs of the model would be
   * used. You can inspect intermediate nodes of the model by adding them to
   * the outputs array.
   * @param isFunctionExecution Optional. Flag for executing a function.
   * @param tensorArrayMap Optional, global TensorArray map by id. Used for
   * function execution.
   * @param tensorArrayMap Optional global TensorList map by id. Used for
   * function execution.
   */
  private async _executeAsync(
      inputs: NamedTensorMap, execution: AsyncExecution): Promise<Tensor[]> {
    let {outputs} = execution;
    const {isFunctionExecution, tensorArrayMap, tensorListMap} = execution;
    // Dispose any tensors from a prior run to avoid leaking them.
    this.disposeIntermediateTensors();
    if (!isFunctionExecution) {
      inputs = this.mapInputs(inputs);
      this.checkInputs(inputs);
      this.checkInputShapeAndType(inputs);
      outputs = this.mapOutputs(outputs);
      this.checkOutputs(outputs);
    }

    this.refreshIntermediateTensorPolicy();

    const context = new ExecutionContext(
        this.weightMap, tensorArrayMap, tensorListMap, this.functionExecutorMap,
        // CG305: The parse-name cache retains tuples with an optional output label.
        //@cg-expect-error
        this.parseNodeNameCache);

    if (this.keepIntermediateTensors) {
      this.clonedTensorsMap = this.cloneTensorMap(this.weightMap);
    }

    // Graph with control flow op requires runtime evaluation of the execution
    // order, while without control flow the execution order is pre-determined
    // in the compile method.
    const tensorsMap = await this.executeWithControlFlow(
        inputs, context, outputs, isFunctionExecution);
    const results = outputs.map(name => getTensor(name, tensorsMap, context));

    // dispose all the intermediate tensors
    const outputIds = results.map(t => t.id);
    const inputIds = Object.values(inputs).map(input => input.id);
    const keepIds =
        new Set<number>([...outputIds, ...inputIds, ...this.weightIds]);

    Object.values(tensorsMap).forEach(tensorsList => {
      tensorsList.forEach(tensor => {
        if (tensor && !tensor.isDisposed && !keepIds.has(tensor.id)) {
          tensor.dispose();
        }
      });
    });

    // dispose the context for the root executor
    // CG305: Only root execution disposes the context; function executors have a parent.
    //@cg-expect-error
    if (this.parent == null) {
      context.dispose(keepIds);
    }

    return results;
  }

  async executeFunctionAsync(
      inputs: Tensor[], tensorArrayMap: TensorArrayMap,
      tensorListMap: TensorListMap): Promise<Tensor[]> {
    const mappedInputs = inputs.reduce((map, tensor, index) => {
      const input = util.requiredProperty(this.inputs, index,
          () => new Error(`Missing function input at index ${index}`));
      setGraphEntry(map, input.name, tensor);
      return map;
    }, {} as NamedTensorMap);

    return this._executeAsync(mappedInputs, {
      outputs: this.outputNodes, isFunctionExecution: true,
      tensorArrayMap, tensorListMap
    });
  }

  /**
   * When there are control flow nodes in the graph, the graph execution use
   * ExecutionContext to keep track of the frames and loop iterators.
   * @param inputs placeholder tensors for the graph.
   * @param context the execution context object for current execution.
   * @param outputNames Optional. output node name from the Tensorflow model,
   * if no outputs are specified, the default outputs of the model would be
   * used. You can inspect intermediate nodes of the model by adding them to
   * the outputs array.
   * @param isFunctionExecution Flag for executing a function.
   */
  private async executeWithControlFlow(
      // CG305: Control-flow execution accepts omitted output names and selects the graph defaults.
      //@cg-expect-error
      inputs: NamedTensorMap, context: ExecutionContext, outputNames?: string[],
      // CG305: The optional function-execution flag distinguishes a top-level invocation from a nested function.
      //@cg-expect-error
      isFunctionExecution?: boolean): Promise<NamedTensorsMap> {
    const names = Object.keys(inputs);
    const {inputNodes, outputNodes, outputNodeNameSet} =
        this.resolveExecutionNodes(names, outputNames);

    const {usedNodes, missingInputs, dynamicNode, syncInputs} =
        getExecutionSubgraph(
            inputs, outputNodes, this.weightMap, this._initNodes);

    // First nodes to execute include inputNodes, weights, and initNodes.
    const stack: NodeWithContexts[] = [
      ...inputNodes, ...this.graph.weights, ...(this._initNodes || [])
    ].map(node => {
      return {node, contexts: context.currentContext};
    });
    const tensorsMap = this.createExecutionTensorMap(inputs, null, false);
    const intermediateTensorConsumerCount = new Map<number, number>();
    const tensorsToKeep = this.getFrozenTensorIds(tensorsMap);
    const added: {[key: string]: boolean} = {};
    const worklist: GraphWorklist = {
      stack, context, tensorMap: tensorsMap, added, tensorsToKeep,
      outputNodeNameSet, intermediateTensorConsumerCount, usedNodes
    };
    while (stack.length > 0) {
      const promises = this.processStack(worklist);
      await Promise.all(promises);
    }
    if (dynamicNode == null && !isFunctionExecution) {
      console.warn(
          `This model execution did not contain any nodes with control flow ` +
          `or dynamic output shapes. You can use model.execute() instead.`);
    }
    const missingOutputs =
        outputNodes
            .filter(
                node => !isControlFlow(node) &&
                    !getTensor(node.name, tensorsMap, context))
            .map(node => node.name);
    if (missingOutputs.length > 0) {
      const alternativeMsg = dynamicNode != null ?
          `Alternatively, to avoid the dynamic ops, use model.execute() ` +
              `and specify the inputs [${syncInputs}]` : '';
      throw new Error(
          `Cannot compute the outputs [${missingOutputs}] from the provided ` +
          `inputs [${names}]. Consider providing the following inputs: ` +
          `[${missingInputs}]. ${alternativeMsg}`);
    }
    return tensorsMap;
  }

  private processStack(worklist: GraphWorklist) {
    const {stack, context, tensorMap, added, usedNodes} = worklist;
    const promises: Array<Promise<Tensor[]>> = [];
    while (stack.length > 0) {
      const item = stack.pop() ?? null;
      if (item == null) {
        throw new Error('Missing pending graph node');
      }
      context.currentContext = item.contexts;
      // CG313: destructuring assigns nodeName in both graph-context paths.
      //@cg-expect-error
      let nodeName = '';
      // The tensor of the Enter op with isConstant set should be set
      // in the parent scope, so it will be available as constant for the
      // whole loop.
      if (item.node.op === 'Enter' &&
          getParamValue('isConstant', item.node, tensorMap, context)) {
        [nodeName] = getNodeNameAndIndex(item.node.name, context);
      }

      // only process nodes that are not in the tensorMap yet, this include
      // inputNodes and internal initNodes.
      if (ownGraphEntry(tensorMap, item.node.name) != null) {
        processChildNodes(
            item.node, stack, context, tensorMap, added, usedNodes);
        continue;
      }
      const tensors =
          executeOp(item.node, tensorMap, context, this._resourceManager);
      if (!nodeName) {
        [nodeName] = getNodeNameAndIndex(item.node.name, context);
      }
      const currentContext = context.currentContext;
      if (util.isPromise(tensors)) {
        promises.push(tensors.then(t => {
          setGraphEntry(tensorMap, nodeName, t);
          if (this.keepIntermediateTensors) {
            setGraphEntry(this.clonedTensorsMap, nodeName, this.cloneTensorList(t));
          }
          context.currentContext = currentContext;
          checkTensorForDisposal(nodeName, item.node, worklist);
          processChildNodes(
              item.node, stack, context, tensorMap, added, usedNodes);
          return t;
        }));
        continue;
      }
      setGraphEntry(tensorMap, nodeName, tensors);
      if (this.keepIntermediateTensors) {
        setGraphEntry(this.clonedTensorsMap, nodeName, this.cloneTensorList(tensors));
      }
      checkTensorForDisposal(nodeName, item.node, worklist);
      processChildNodes(
          item.node, stack, context, tensorMap, added, usedNodes);
    }
    return promises;
  }


  /**
   * Releases the memory used by the weight tensors.
   */
  dispose() {
    Object.values(this.weightMap)
        .forEach(tensors => tensors.forEach(tensor => tensor.dispose()));
  }

  private checkInputShapeAndType(inputs: NamedTensorMap) {
    Object.entries(inputs).forEach(([name, input]) => {
      const nodeName = graphNodeName(name);
      const node = this.requireGraphNode(nodeName);
      const shapeParam = ownGraphEntry(node.attrParams, 'shape');
      const shapeValue = shapeParam == null ? null : (shapeParam.value ?? null);
      if (shapeValue) {
        const shape = shapeValue as number[];
        const match = shape.length === input.shape.length &&
            input.shape.every(
                (dim, index) => {
                  const expected = shape[index] ?? null;
                  return expected === -1 || expected === dim;
                });
        util.assert(
            match,
            () => `The shape of dict['${node.name}'] provided in ` +
                `model.execute(dict) must be [${shape}], but was ` +
                `[${input.shape}]`);
      }
      const dtypeParam = ownGraphEntry(node.attrParams, 'dtype');
      const dtype = dtypeParam == null ? null : (dtypeParam.value ?? null);
      if (dtype) {
        util.assert(
            input.dtype === dtype as string,
            () => `The dtype of dict['${node.name}'] provided in ` +
                `model.execute(dict) must be ` +
                `${dtype}, but was ${input.dtype}`);
      }
    });
  }

  private mapInputs(inputs: NamedTensorMap): NamedTensorMap {
    const result: NamedTensorMap = {};
    const signatureInputs: {[key: string]: ITensorInfo} = this._signature == null ? {} :
        (this._signature.inputs ?? {});
    for (const inputName of Object.keys(inputs)) {
      const input = util.requiredProperty(inputs, inputName,
          () => new Error(`Missing tensor for input '${inputName}'`));
      const tensor = ownGraphEntry(signatureInputs, inputName);
      if (tensor == null) {
        setGraphEntry(result, inputName, input);
        continue;
      }
      const {name = null} = tensor;
      if (name == null) {
        throw new Error(`Missing signature tensor name for input '${inputName}'`);
      }
      setGraphEntry(result, name, input);
    }
    return result;
  }

  private requireGraphNode(name: string): Node {
    const node = ownGraphEntry(this.graph.nodes, name);
    if (node == null) {
      throw new Error(`Missing graph node '${name}'`);
    }
    return node;
  }

  private checkInputs(inputs: NamedTensorMap) {
    const notInGraph = Object.keys(inputs).filter(name => {
      const nodeName = graphNodeName(name);
      return ownGraphEntry(this.graph.nodes, nodeName) == null;
    });
    if (notInGraph.length > 0) {
      throw new Error(
          `The dict provided in model.execute(dict) has ` +
          `keys: [${notInGraph}] that are not part of graph`);
    }
  }

  private mapOutputs(outputs: string[]): string[] {
    const signatureOutputs: {[key: string]: ITensorInfo} = this._signature == null ? {} :
        (this._signature.outputs ?? {});
    return outputs.map(name => {
      const tensor = ownGraphEntry(signatureOutputs, name);
      if (tensor == null) {
        return name;
      }
      const {name: tensorName = null} = tensor;
      if (tensorName == null) {
        throw new Error(`Missing signature tensor name for output '${name}'`);
      }
      return tensorName;
    }, {});
  }

  private checkOutputs(outputs: string[]): void {
    outputs.forEach(name => {
      const normalizedName = graphNodeName(name);
      if (ownGraphEntry(this.graph.nodes, normalizedName) == null) {
        throw new Error(`The output '${name}' is not found in the graph`);
      }
    });
  }
}

/**
 * The worklist counts remaining consumers of intermediate tensors, not
 * ownership of graph inputs or outputs. Only a counted tensor can be released
 * at its last consumer; control-flow nodes cannot use this static lifetime
 * rule because their dependencies may be evaluated again in another frame.
 * Kept tensors and frozen input/weight IDs therefore remain live regardless
 * of the consumer count.
 */
function checkTensorForDisposal(
    nodeName: string, node: Node, worklist: GraphWorklist) {
  const {outputNodeNameSet} = worklist;
  if (isControlFlow(node) || outputNodeNameSet.has(nodeName)) {
    return;
  }
  registerTensorConsumers(nodeName, node, worklist);
  releaseConsumedInputs(node, worklist);
}

/** Register output consumers before releasing inputs, since outputs may alias inputs. */
function registerTensorConsumers(
    nodeName: string, node: Node, worklist: GraphWorklist): void {
  const {tensorMap, intermediateTensorConsumerCount} = worklist;
  const nodeTensors = util.requiredProperty(tensorMap, nodeName,
      () => new Error(`Missing tensors for executed node '${nodeName}'`));
  for (const tensor of nodeTensors) {
    if (tensor == null) {
      continue;
    }
    const count = intermediateTensorConsumerCount.get(tensor.id) ?? 0;
    intermediateTensorConsumerCount.set(tensor.id, count + node.children.length);
  }
}

/** Release only the dependencies of the current execution frame. */
function releaseConsumedInputs(node: Node, worklist: GraphWorklist): void {
  const {tensorMap, context} = worklist;
  for (const input of node.inputs) {
    // Skip any control flow nodes, since its dependency is tricky to track
    // correctly.
    if (isControlFlow(input)) {
      continue;
    }

    const tensors =
        getTensorsForCurrentContext(input.name, tensorMap, context);
    if (tensors == null) {
      continue;
    }

    for (const tensor of tensors) {
      releaseCountedTensor(tensor, worklist);
    }
  }
}

/** A count of one means the final consumer has finished; absent counts
 * represent tensors whose lifetime is managed elsewhere. */
function releaseCountedTensor(tensor: Tensor, worklist: GraphWorklist): void {
  const {tensorsToKeep, intermediateTensorConsumerCount} = worklist;
  if (!tensor || tensor.kept || tensorsToKeep.has(tensor.id)) {
    return;
  }
  const count = intermediateTensorConsumerCount.get(tensor.id) ?? null;
  if (count === 1) {
    tensor.dispose();
    intermediateTensorConsumerCount.delete(tensor.id);
    return;
  }
  if (count != null) {
    intermediateTensorConsumerCount.set(tensor.id, count - 1);
  }
}

function checkLiveTensorDisposal(
    node: Node, tensorMap: NamedTensorsMap, context: ExecutionContext,
    tensorsToKeep: Set<number>, outputNodeNameSet: Set<string>,
    liveUntilNodes: Node[] = null) {
  function isNonDisposableNode(node: Node) {
    // Skip output nodes and any control flow nodes, since its dependency is
    // tricky to track correctly.
    return isControlFlow(node) || outputNodeNameSet.has(node.name);
  }

  if (isControlFlow(node) || liveUntilNodes == null) {
    return;
  }

  for (const nodeToDispose of liveUntilNodes) {
    if (isNonDisposableNode(nodeToDispose)) {
      continue;
    }
    const tensors = getTensorsForCurrentContext(
        nodeToDispose.name, tensorMap, context);
    for (const tensor of tensors) {
      if (!tensor || tensor.kept || tensorsToKeep.has(tensor.id)) {
        continue;
      }
      tensor.dispose();
    }
  }
}

function processChildNodes(
    node: Node, stack: NodeWithContexts[], context: ExecutionContext,
    tensorMap: NamedTensorsMap, added: {[key: string]: boolean},
    usedNodes: Set<string>) {
  node.children.forEach((childNode) => {
    const [nodeName, ] = getNodeNameAndIndex(childNode.name, context);
    if (ownGraphEntry(added, nodeName) || !usedNodes.has(childNode.name)) {
      return;
    }
    // Merge may run as soon as any input is available; other ops need all.
    const hasValue = (name: string) => !!getTensor(name, tensorMap, context);
    const ready = childNode.op === 'Merge' ?
        childNode.inputNames.some(hasValue) :
        childNode.inputNames.every(hasValue);
    if (ready) {
      setGraphEntry(added, nodeName, true);
      stack.push({contexts: context.currentContext, node: childNode});
    }
  });
}
