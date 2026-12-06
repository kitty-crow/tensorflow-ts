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

import {ENGINE} from '../../engine';
import {customGrad} from '../../gradients';
import {_FusedMatMul, _FusedMatMulAttrs, _FusedMatMulInputs} from '../../kernel_names';
import {Tensor, Tensor3D} from '../../tensor';
import {GradSaveFunc} from '../../tensor_types';
import {makeTypesMatch} from '../../tensor_util';
import {convertToTensor} from '../../tensor_util_env';
import {TensorLike} from '../../types';
import * as util from '../../util';

import {add} from '../add';
import * as broadcast_util from '../broadcast_util';
import {Activation} from '../fused_types';
import {applyActivation, getFusedBiasGradient, getFusedDyActivation, shouldFuse} from '../fused_util';
import {matMul as unfusedMatMul} from '../mat_mul';
import {matchedBinaryInputs, op} from '../operation';
import {reshape} from '../reshape';
import {matMulDimensions, requiredKernelEntry} from '../shape_dimension';

/**
 * Computes the dot product of two matrices with optional activation and bias.
 *
 * ```js
 * const a = tf.tensor2d([-1, -2], [1, 2]);
 * const b = tf.tensor2d([1, 2, 3, 4], [2, 2]);
 * const bias = tf.tensor2d([1, 2], [1, 2]);
 *
 * tf.fused.matMul({a, b, bias, activation: 'relu'}).print();
 * ```
 *
 * @param obj An object with the following properties:
 * - `a` First matrix in dot product operation.
 * - `b` Second matrix in dot product operation.
 * - `transposeA` If true, `a` is transposed before multiplication.
 * - `transposeB` If true, `b` is transposed before multiplication.
 * - `bias` Matrix to be added to the result.
 * - `activation` Name of activation kernel (defaults to `linear`).
 * - `preluActivationWeights` Tensor of prelu weights.
 * - `leakyreluAlpha` Alpha of leakyrelu.
 */
function fusedMatMul_({
  a,
  b,
  transposeA = false,
  transposeB = false,
  // CG305: Bias may be omitted to request an unbiased multiplication.
  //@cg-expect-error
  bias,
  activation = 'linear',
  // CG305: PReLU weights may be absent when the selected activation does not require them.
  //@cg-expect-error
  preluActivationWeights,
  leakyreluAlpha = 0.2,
}: {
  a: Tensor|TensorLike,
  b: Tensor|TensorLike,
  // CG305: Public fused matmul defaults omitted transposeA to false.
  //@cg-expect-error
  transposeA?: boolean,
  // CG305: Public fused matmul defaults omitted transposeB to false.
  //@cg-expect-error
  transposeB?: boolean,
  // CG305: Public fused matmul accepts omitted bias.
  //@cg-expect-error
  bias?: Tensor|TensorLike,
  // CG305: Public fused matmul defaults omitted activation to linear.
  //@cg-expect-error
  activation?: Activation,
  // CG305: Public fused matmul accepts omitted PReLU weights for other activations.
  //@cg-expect-error
  preluActivationWeights?: Tensor
  // CG305: Public fused matmul defaults omitted leakyreluAlpha to 0.2.
  //@cg-expect-error
  leakyreluAlpha?: number
}): Tensor {
    if (shouldFuse(ENGINE.state.gradientDepth, activation) === false) {
      const result = unfusedMatMul(a, b, transposeA, transposeB);
      const biasedResult = bias != null ? add(result, bias) : result;

      return applyActivation(
                 biasedResult, activation, preluActivationWeights, leakyreluAlpha);
    }

    const {a: $a, b: $b} = matchedBinaryInputs(a, b, 'fused matMul');

    const {innerShapeA, innerShapeB, outerShapeA, outerShapeB} =
        matMulDimensions($a.shape, $b.shape, transposeA, transposeB);

    const outerDimsA = $a.shape.slice(0, -2);
    const outerDimsB = $b.shape.slice(0, -2);
    const batchDimA = util.sizeFromShape(outerDimsA);
    const batchDimB = util.sizeFromShape(outerDimsB);

    util.assert(
        innerShapeA === innerShapeB,
        () => `Error in fused matMul: inner shapes (${innerShapeA}) and (` +
            `${innerShapeB}) of Tensors with shapes ${$a.shape} and ` +
            `${$b.shape} and transposeA=${transposeA}` +
            ` and transposeB=${transposeB} must match.`);

    const outShapeOuterDims = broadcast_util.assertAndGetBroadcastShape(
        $a.shape.slice(0, -2), $b.shape.slice(0, -2));
    const outShape = outShapeOuterDims.concat([outerShapeA, outerShapeB]);

    const a3D: Tensor3D = transposeA ?
        reshape($a, [batchDimA, innerShapeA, outerShapeA]) :
        reshape($a, [batchDimA, outerShapeA, innerShapeA]);
    const b3D: Tensor3D = transposeB ?
        reshape($b, [batchDimB, outerShapeB, innerShapeB]) :
        reshape($b, [batchDimB, innerShapeB, outerShapeB]);

    let $bias: Tensor;
    if (bias != null) {
      $bias = convertToTensor(bias, 'bias', 'fused matMul');
      [$bias] = makeTypesMatch($bias, $a);

      broadcast_util.assertAndGetBroadcastShape(outShape, $bias.shape);
    }

    let $preluActivationWeights: Tensor;
    if (preluActivationWeights != null) {
      $preluActivationWeights = convertToTensor(
          preluActivationWeights, 'prelu weights', 'fused matMul');
    }

    const grad = (dy: Tensor3D, saved: Tensor[]) => {
      const a3D = requiredKernelEntry(saved, 0);
      const b3D = requiredKernelEntry(saved, 1);
      const y = requiredKernelEntry(saved, 2);
      // we reshape dy because the result of the forward is not
      // necessarily going to be a 3d tensor due to a reshape done at the end of
      // the customOp.
      const dyActivation =
          getFusedDyActivation(reshape(dy, y.shape), y, activation);
      const aDer = transposeA ?
          unfusedMatMul(b3D, dyActivation, transposeB, true) :
          unfusedMatMul(dyActivation, b3D, false, !transposeB);
      const bDer = transposeB ?
          unfusedMatMul(dyActivation, a3D, true, transposeA) :
          unfusedMatMul(a3D, dyActivation, !transposeA, false);

      if (bias != null) {
        const biasDer = getFusedBiasGradient(requiredKernelEntry(saved, 3), dyActivation);
        return [aDer, bDer, biasDer];
      } else {
        return [aDer, bDer];
      }
    };

    const inputs = {
      a: a3D,
      b: b3D,
      bias: $bias,
      preluActivationWeights: $preluActivationWeights
    } satisfies _FusedMatMulInputs;
    const attrs = {transposeA, transposeB, activation, leakyreluAlpha} satisfies _FusedMatMulAttrs;

    // Depending on the the params passed in we will have different number of
    // inputs and thus a a different number of elements in the gradient.
    if (bias == null) {
      const customOp =
          customGrad((a3D: Tensor3D, b3D: Tensor3D, save: GradSaveFunc) => {
            const res =
                // tslint:disable-next-line: no-unnecessary-type-assertion
                ENGINE.runKernel(
                    _FusedMatMul, inputs,
                    attrs) as Tensor;

            save([a3D, b3D, res]);

            return {value: reshape(res, outShape), gradFunc: grad};
          });
      return customOp(a3D, b3D);
    } else {
      const customOpWithBias = customGrad(
          (a3D: Tensor3D, b3D: Tensor3D, $bias: Tensor, save: GradSaveFunc) => {
            const res =
                // tslint:disable-next-line: no-unnecessary-type-assertion
                ENGINE.runKernel(
                    _FusedMatMul, inputs,
                    attrs) as Tensor;

            save([a3D, b3D, res, $bias]);

            return {value: reshape(res, outShape), gradFunc: grad};
          });

      return customOpWithBias(a3D, b3D, $bias);
    }
  }

  export const matMul = /* @__PURE__ */ op({fusedMatMul_});
