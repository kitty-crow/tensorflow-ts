/**
 * @license
 * Copyright 2023 Google LLC.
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

/**
 *  Cached MHA layer based on `MultiHeadAttention`.
 */

/* Original source: keras_nlp/layers/modeling/cached_multi_head_attention.py */
import { Tensor, cast, einsum, mul, reciprocal, serialization, sqrt, stack, tidy } from '@tensorflow/tfjs-core';

import { ValueError } from '../../../errors';
import { MultiHeadAttention } from '../multihead_attention';
import { sliceUpdate } from '../utils';

export declare interface CachedMultiHeadAttentionOptions {
  /**
   * Query `Tensor` of shape `(B, T, dim)`.
   */

  /**
   * Value `Tensor` of shape `(B, S*, dim)`. If `cache` is `null`, `S*`
   * must equal `S` and match the shape of `attentionMask`. If `cache` is
   * not `null`, `S*` can be any length less than `S`, and the computed
   * value will be spliced into `cache` at `cacheUpdateIndex`.
   */
  value: Tensor;

  /**
   * Key `Tensor` of shape `(B, S*, dim)`.  If `cache` is `null`, `S*` must
   * equal `S` and match the shape of `attentionMask`. If `cache` is not `null`,
   * `S*` can be any length less than `S`, and the computed value will be
   * spliced into `cache` at `cacheUpdateIndex`.
   */
  // CG305: An omitted key selects the value tensor.
  //@cg-expect-error
  key?: Tensor;

  /**
   * A boolean mask of shape `(B, T, S)`. `attentionMask` prevents
   * attention to certain positions. The boolean mask specifies which
   * query elements can attend to which key elements, 1 indicates
   * attention and 0 indicates no attention. Broadcasting can happen for
   * the missing batch dimensions and the head dimension.
   */
  // CG305: Attention without a mask is supported.
  //@cg-expect-error
  attentionMask?: Tensor;

  /**
   * A dense float Tensor. The key/value cache, of shape
   * `[B, 2, S, numHeads, keyDims]`, where `S` must agree with the
   * `attentionMask` shape. This argument is intended for use during
   * generation to avoid recomputing intermediate state.
   */
  // CG305: The cache is optional for training and uncached inference.
  //@cg-expect-error
  cache?: Tensor;

  /**
   * Integer or Integer `Tensor`. The index at which to update `cache`
   * (usually the index of the current token being processed when running
   * generation). If `cacheUpdateIndex=null` while `cache` is set, the cache
   * will not be updated.
   */
  // CG305: An omitted cache update index selects read-only cache use.
  //@cg-expect-error
  cacheUpdateIndex?: number;
}

/**
 * MultiHeadAttention layer with cache support.
 *
 * This layer is suitable for use in autoregressive decoding. It can be use
 * to cache decoder self-attention and cross-attention. The forward pass
 * can happen in one of three modes:
 * - No cache, same as regular multi-head attention.
 * - Static cache (`cacheUpdateIndex` is None). In this case, the
 *     cached key/value projections will be used and the input values will
 *     be ignored.
 * - Updated cache (`cacheUpdateIndex` is not None). In this case, new
 *     key/value projections are computed using the input, and spliced into
 *     the cache at the specified index.
 *
 * Note that caching is useful only during inference and should not be used
 * during training.
 *
 * We use the notation `B`, `T`, `S` below, where `B` is the batch dimension,
 * `T` is the target sequence length, and `S` in the source sequence length.
 * Note that during generative decoding, `T` is usually 1 (you are
 * generating a target sequence of length one to predict the next token).
 *
 * Returns:
 *     An `(attentionOutput, cache)` tuple. `attentionOutput` is the result
 *     of the computation, of shape `(B, T, dim)`, where `T` is for target
 *     sequence shapes and `dim` is the query input last dimension if
 *     `outputShape` is `null`. Otherwise, the multi-head outputs are
 *     projected to the shape specified by `outputShape`. `cache` is the
 *     updated cache.
 */
export class CachedMultiHeadAttention extends MultiHeadAttention {

  override call(
    query: Tensor, kwargs: CachedMultiHeadAttentionOptions
  ): Tensor {
    return this.callAndReturnCache(query, kwargs)[0];
  }

  /**
   * Exactly like `call` except also returns the updated cache.
   */
  callAndReturnCache(
    query: Tensor,
    {
      value,
      // CG305: Preserve the optional key at the public attention boundary.
      //@cg-expect-error
      key,
      // CG305: Preserve the optional mask at the public attention boundary.
      //@cg-expect-error
      attentionMask,
      // CG305: Preserve the absent cache at the public attention boundary.
      //@cg-expect-error
      cache,
      // CG305: Preserve the optional cache update index.
      //@cg-expect-error
      cacheUpdateIndex
    } : CachedMultiHeadAttentionOptions
  ): [Tensor, Tensor] {
    // CG305: The tidy callback returns the attention tensor together with the original or updated optional cache.
    //@cg-expect-error
    return tidy(() => {
      if (!this.builtFromSignature) {
        this.buildFromSignature(
          query.shape, value.shape, key ? key.shape : null);
      }
      if (key == null) {
        key = value;
      }

      query = this.queryDense.apply(query) as Tensor;
      // If cache is not `null`, we will use the cache to compute the final key
      // and value tensors. If `cacheUpdateIndex` is not `null`, we will first
      // update the cache before use. To do this, we first call the
      // `keyDense` and `valueDense` layers, and copy the outputs into the
      // cache at the specified index. `cache = null` handles the training
      // case, where we don't use the cache at all.
      if (cache == null && cacheUpdateIndex != null) {
        throw new ValueError(
          '`cacheUpdateIndex` should not be set if `cache` is `null`. ' +
          `Received: cache=${cache}, cacheUpdateIndex=${cacheUpdateIndex}`
        );
      }
      if (cache != null) {
        [key, value, cache] = this.resolveCache(
            cache, key, value, cacheUpdateIndex);
      } else {
        key = this.keyDense.apply(key) as Tensor;
        value = this.valueDense.apply(value) as Tensor;
      }

      query = mul(query, reciprocal(sqrt(cast(this.keyDim, query.dtype))));
      let attentionScores = einsum(this.dotProductEquation, key, query);
      attentionScores = this.maskedSoftmax(attentionScores, attentionMask);
      attentionScores = this.dropoutLayer.apply(attentionScores) as Tensor;

      let attentionOutput =
        einsum(this.combineEquation, attentionScores, value);
      attentionOutput = this.outputDense.apply(attentionOutput) as Tensor;

      // CG305: Uncached attention returns the original absent cache rather than substituting a tensor.
      //@cg-expect-error
      return [attentionOutput, cache];
    });
  }

  /** Read static projections, or splice a new projection into the cache. */
  private resolveCache(
      // CG305: An absent update index must read static cache projections without updating them.
      //@cg-expect-error
      cache: Tensor, key: Tensor, value: Tensor, updateIndex: number|undefined):
      [Tensor, Tensor, Tensor] {
    const keyCache = cache.gather([0], 1).squeeze();
    const valueCache = cache.gather([1], 1).squeeze();
    if (updateIndex == null) {
      return [keyCache, valueCache, cache];
    }
    const keyUpdate = this.keyDense.apply(key) as Tensor;
    const valueUpdate = this.valueDense.apply(value) as Tensor;
    const start = [0, updateIndex, 0, 0];
    const nextKey = sliceUpdate(keyCache, start, keyUpdate);
    const nextValue = sliceUpdate(valueCache, start, valueUpdate);
    return [nextKey, nextValue, stack([nextKey, nextValue], 1)];
  }
}
serialization.registerClass(CachedMultiHeadAttention);
