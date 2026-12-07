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

import {requiredKernelEntry} from '../ops/shape_dimension';
import {requiredNamedEntry, requiredNumericEntry} from '../util_base';
import {ENGINE} from '../engine';
import {dispose, tidy} from '../globals';
import {abs} from '../ops/abs';
import {add} from '../ops/add';
import {div} from '../ops/div';
import {maximum} from '../ops/maximum';
import {mul} from '../ops/mul';
import {scalar} from '../ops/scalar';
import {sub} from '../ops/sub';
import {zerosLike} from '../ops/zeros_like';
import {ConfigDict, Serializable, SerializableConstructor} from '../serialization';
import {Variable} from '../tensor';
import {NamedTensor, NamedVariableMap} from '../tensor_types';

import {Optimizer, OptimizerVariable, gradientNames, gradientAt, getOrCreateOptimizerVariable} from './optimizer';

export class AdamaxOptimizer extends Optimizer {
  /** @nocollapse */
  static get className() {
    // Name matters for Python compatibility.
    // This is a getter instead of a property because when it's a property, it
    // prevents the entire class from being tree-shaken.
    return 'Adamax';
  }
  private accBeta1: Variable;
  private iteration: Variable;

  private accumulatedFirstMoment: OptimizerVariable[] = [];
  private accumulatedWeightedInfNorm: OptimizerVariable[] = [];

  constructor(
      protected learningRate: number, protected beta1: number,
      protected beta2: number, protected epsilon: number = null,
      protected decay = 0.0) {
    super();

    tidy(() => {
      this.iteration = scalar(0).variable();
      this.accBeta1 = scalar(beta1).variable();
    });

    if (epsilon == null) {
      this.epsilon = ENGINE.backend.epsilon();
    }
  }

  applyGradients(variableGradients: NamedVariableMap|NamedTensor[]) {
    const variableNames = gradientNames(variableGradients);

    tidy(() => {
      const oneMinusAccBeta1 = sub(1, this.accBeta1);
      const lr =
          div(-this.learningRate, add(mul(this.iteration, this.decay), 1));

      variableNames.forEach((name, i) => {
        const value = requiredNamedEntry(ENGINE.registeredVariables, name);
        getOrCreateOptimizerVariable(this.accumulatedFirstMoment, i, `${name}/m`,
            () => zerosLike(value).variable(false));
        getOrCreateOptimizerVariable(this.accumulatedWeightedInfNorm, i, `${name}/v`,
            () => zerosLike(value).variable(false));

        const gradient = gradientAt(variableGradients, name, i);
        if (gradient == null) {
          return;
        }

        const firstMoment = requiredKernelEntry(this.accumulatedFirstMoment, i).variable;
        const weightedInfNorm = requiredKernelEntry(this.accumulatedWeightedInfNorm, i).variable;

        const newFirstMoment =
            add(mul(firstMoment, this.beta1), mul(gradient, 1 - this.beta1));

        const ut0 = mul(weightedInfNorm, this.beta2);
        const ut1 = abs(gradient);

        const newWeightedInfNorm = maximum(ut0, ut1);

        firstMoment.assign(newFirstMoment);
        weightedInfNorm.assign(newWeightedInfNorm);

        const newValue =
            add(mul(div(lr, oneMinusAccBeta1),
                    div(newFirstMoment, add(newWeightedInfNorm, this.epsilon))),
                value);

        value.assign(newValue);
      });

      this.iteration.assign(add(this.iteration, 1));
      this.accBeta1.assign(mul(this.accBeta1, this.beta1));
    });
    this.incrementIterations();
  }

  override dispose(): void {
    this.accBeta1.dispose();
    this.iteration.dispose();

    if (this.accumulatedFirstMoment != null) {
      dispose(this.accumulatedFirstMoment.map(v => v.variable));
    }
    if (this.accumulatedWeightedInfNorm != null) {
      dispose(this.accumulatedWeightedInfNorm.map(v => v.variable));
    }
  }

  override async getWeights(): Promise<NamedTensor[]> {
    // The iteration count precedes the first moments and weighted infinity norms.
    const slots = [
      ...this.accumulatedFirstMoment, ...this.accumulatedWeightedInfNorm
    ];
    return [await this.saveIterations(),
      ...slots.map(slot => ({name: slot.originalName, tensor: slot.variable}))];
  }

  override async setWeights(weightValues: NamedTensor[]): Promise<void> {
    const step = requiredKernelEntry(weightValues, 0);
    if (step.name !== 'iter' || step.tensor.rank !== 0 ||
        step.tensor.dtype !== 'int32' || (weightValues.length - 1) % 2 !== 0) {
      throw new Error('Invalid Adamax checkpoint layout.');
    }
    const iterations = requiredNumericEntry(await step.tensor.data(), 0);
    if (!Number.isSafeInteger(iterations) || iterations < 0) {
      throw new Error('Invalid Adamax iteration count.');
    }

    const count = (weightValues.length - 1) / 2;
    const first: OptimizerVariable[] = [];
    const norm: OptimizerVariable[] = [];
    try {
      for (let i = 0; i < count; i++) {
        const m = requiredKernelEntry(weightValues, 1 + i);
        const v = requiredKernelEntry(weightValues, 1 + count + i);
        first.push({originalName: m.name, variable: m.tensor.variable(false)});
        norm.push({originalName: v.name, variable: v.tensor.variable(false)});
      }
      tidy(() => {
        this.iteration.assign(scalar(iterations));
        this.accBeta1.assign(scalar(Math.pow(this.beta1, iterations + 1)));
      });
    } catch (error) {
      dispose([...first, ...norm].map(slot => slot.variable));
      // CG305: A failed optimiser restore rethrows the original arbitrary failure after disposing allocated variables.
      //@cg-expect-error
      throw error;
    }
    dispose([...this.accumulatedFirstMoment, ...this.accumulatedWeightedInfNorm]
        .map(slot => slot.variable));
    this.accumulatedFirstMoment = first;
    this.accumulatedWeightedInfNorm = norm;
    this.iterations_ = iterations;
  }

  getConfig(): ConfigDict {
    return {
      'learningRate': this.learningRate,
      'beta1': this.beta1,
      'beta2': this.beta2,
      'epsilon': this.epsilon,
      'decay': this.decay
    };
  }

  /** @nocollapse */
  static override fromConfig<T extends Serializable>(
      cls: SerializableConstructor<T>, config: ConfigDict): T {
    return new cls(
        // CG305: Forward the original config entries to the supplied constructor, including inherited values and undefined for omitted keys.
        //@cg-expect-error
        config['learningRate'], config['beta1'], config['beta2'],
        // CG305: Forward the original config entries to the supplied constructor, including inherited values and undefined for omitted keys.
        //@cg-expect-error
        config['epsilon'], config['decay']);
  }
}
