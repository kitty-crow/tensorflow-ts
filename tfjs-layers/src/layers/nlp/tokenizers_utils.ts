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

/* Original source: keras-nlp/byte_pair_tokenizer.py */

import { Tensor, tensor } from '@tensorflow/tfjs-core';
import { ValueError } from '../../errors';
import {requiredElement} from '../../utils/generic_utils';
import { matchAll } from './match_all_polyfill';
import { tensorArrTo2DArr, tensorToArr } from './utils';

export function bytesToUnicode(): [Uint8Array, string[]] {
  const inclusiveRange = (start: number, end: number): number[] => {
    const result = Array.from({length: end - start + 1}, () => 0);
    for (let i = 0; i < result.length; i++) {
      result[i] = start + i;
    }
    return result;
  };

  const bs = [
    ...inclusiveRange('!'.charCodeAt(0), '~'.charCodeAt(0)),
    ...inclusiveRange('¡'.charCodeAt(0), '¬'.charCodeAt(0)),
    ...inclusiveRange('®'.charCodeAt(0), 'ÿ'.charCodeAt(0))
  ];

  const cs = [...bs];
  let n = 0;

  // Removes mapping an int to a whitespace character
  for (let b = 0; b < 2 ** 8; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(2 ** 8 + n);
      n++;
    }
  }

  const chars = cs.map(n => String.fromCharCode(n));

  // TODO(orderique): Verify same functionality.
  const bytes = Uint8Array.from(bs);

  return [bytes, chars];
}

/**
 * StaticHashTable includes a `lookup` function for multiple keys at once.
 */
export class StaticHashTable<K, V extends number|string> {
  private _map: Map<K, V>;

  constructor(keys: K[], values: V[], private readonly defaultValue: V) {
    if (keys.length !== values.length) {
      throw new ValueError(`keys and values arrays must be same length.
        Instead got lengths ${keys.length} and ${values.length}.`
      );
    }
    const keyValPairs: Array<[K, V]> = [];
    for (const [idx, key] of keys.entries()) {
      const val = requiredElement(values, idx);
      keyValPairs.push([key, val]);
    }

    this._map = new Map(keyValPairs);
  }

  get(key: K): V {
    return this._map.get(key) ?? this.defaultValue;
  }

  lookup(keys: Tensor[]): Tensor[] {
    const values = keys.map(t => {
      const innerValues: V[] = [];
      // CG305: Tensor dataSync has a dtype-dependent return type; the existing generic lookup accepts the tensor keys.
      //@cg-expect-error
      for (const key of t.dataSync() as unknown as K[]) {
        innerValues.push(this.get(key));
      }

      return tensor(innerValues, t.shape);
    });

    return values;
  }
}

export function createStaticHashtable<K, V extends number|string>(
  keys: K[], values: V[], defaultVal: V): StaticHashTable<K, V> {

  return new StaticHashTable(keys, values, defaultVal);
}

/**
 * Cache that stores the encoded result of seen tokens.
 *
 * The cache key is string tensor or python strings, and the value is split
 * tokens joined by whitespace. For example, "dragonfly" => "dragon fly"
 *
 * Examples:
 *
 * ```js
 * const cache = new BytePairTokenizerCache();
 * cache.insert(["butterfly", "dragonfly"], ["but ter fly", "dragon fly"]);
 * cache.lookup(["butterfly"]);
 * ```
 */
export class BytePairTokenizerCache {
  // TODO(orderique): modify to use id2value map. Debug for correct behavior.
  private _cache: Map<string, string>;

  constructor() {
    this._cache = new Map<string, string>();
  }

  get(key: string): string {
    return this._cache.get(key) ?? '';
  }

  /**
   * Insert token <=> encoded outputs pairs.
   */
  insert(
    keys: Tensor|string[], values: string[]): BytePairTokenizerCache {
    const arrKeys = keys instanceof Tensor ?
      // CG305: The tokenizer accepts tensor keys and array keys with the existing string-key contract.
      //@cg-expect-error
      keys.dataSync() as unknown as string[] : keys;

    for (const [idx, key] of arrKeys.entries()) {
      this._cache.set(key, requiredElement(values, idx));
    }
    return this;
  }

  /**
   * Look up the encoded outputs of given tokens.
   */
  lookup(keys: Tensor|string[]): string[] {
    const arrKeys = keys instanceof Tensor ?
      // CG305: The tensor-key path preserves the original dataSync conversion.
      //@cg-expect-error
      keys.dataSync() as unknown as string[] : keys;
    return arrKeys.map(key => this.get(key));
  }
}

/**
 * Remove certain strings from input tensor.
 */
export function removeStringsFromInputs(
  inputs: Tensor[], stringToRemove: string): Tensor[] {

  const stringArrInputs = tensorArrTo2DArr(inputs) as string[][];
  const filteredStrArrays = stringArrInputs
    .map(arr => arr.filter(s => s !== stringToRemove));

  const filteredTensors = filteredStrArrays.map(arr => tensor(arr));

  return filteredTensors;
}

/**
 * Create alternates for all special tokens that will be not split during
 * tokenization.
 */
export function createAltsForUnsplittableTokens(
  unsplittableTokens: string[]): string[] {

  const prefix = 'ĵ';

  // Trim out splitters.
  const replacePattern: RegExp = /'|\s+|[^\p{L}\p{N}]+/gu;
  return unsplittableTokens.map(
    token => prefix + token.replace(replacePattern, ''));
}

// Typescript and TF handles special spaces differently, we need to
// manually handle special spaces during string split.
const SPECIAL_WHITESPACES = /\u00A0\u2009\u202f\u3000/;

// String splitting regex pattern.
const pL = 'a-zA-ZáàâäãåçéèêëíìîïñóòôöõúùûüýÿæœÁÀÂÄÃÅÇÉÈÊËÍÌÎÏÑÓÒÔÖÕÚÙÛÜÝŸÆŒĵ';
const pN = '0-9';
export const SPLIT_PATTERN_1 = new RegExp(
  `'s|'t|'re|'ve|'m|'ll|'d` +
  `|[\\s${SPECIAL_WHITESPACES.source}]+` +
  `[\\n\\r\\t\\f६${SPECIAL_WHITESPACES.source}]| ?${pL}+|`+
  ` ?${pN}+| ?[^\\s${pL}${pN}${SPECIAL_WHITESPACES.source}]+`,
  'gu'
);

const SPLIT_PATTERN_2 = new RegExp(`[\\s६${SPECIAL_WHITESPACES.source}]\$`);

function flatten<T>(inputs: T[][]): T[] {
  return inputs.reduce(
    (accumulator, value) => accumulator.concat(value), []);
}

/** Split a single string while retaining the original match and delimiter order. */
function splitRegexMatches(
    str: string, regexPattern: RegExp, keepDelimRegexPattern: boolean): string[] {
  // CG305: RegExp matchAll is intentionally iterable and consumed by the existing token scan.
  //@cg-expect-error
  const matches = matchAll(str, regexPattern);

  const splitString: string[] = [];
  let currIdx = 0;
  for (const match of matches) {
    // CG305: The match index is optional in the library declaration; this match originates from matchAll.
    //@cg-expect-error
    const index = match.index;
    const matched = match[0];
    if (index == null || matched == null) {
      throw new Error('Regular expression match is missing its position.');
    }
    const end = index + matched.length;
    splitString.push(str.slice(currIdx, index));
    if (keepDelimRegexPattern) {
      splitString.push(str.slice(index, end));
    }
    currIdx = end;
  }
  if (currIdx !== str.length) {
    splitString.push(str.slice(currIdx, str.length));
  }
  return splitString.filter(s => s);
}

export function regexSplit(
  strs: string[]|string[][],
  delimRegexPattern: RegExp | string,
  keepDelimRegexPattern = false): string[][] {

  // CG305: The tokenizer distinguishes nested string arrays from flat arrays by inspecting the first slot.
  //@cg-expect-error
  if (strs[0] instanceof Array) {
    const mapped = strs.map(arr => regexSplit(
      arr as string[], delimRegexPattern, keepDelimRegexPattern));
    return mapped.map(flatten);
  }

  strs = strs as string[];

  if (!(delimRegexPattern instanceof RegExp)) {
    const delimiter = keepDelimRegexPattern ?
        new RegExp(`(${delimRegexPattern})`) : delimRegexPattern;
    return strs.map(str => str.split(delimiter).filter(s => s));
  }

  const regexPattern = delimRegexPattern.flags.includes('g') ?
    delimRegexPattern
    : new RegExp(delimRegexPattern.source, delimRegexPattern.flags + 'g');

  return strs.map(str => splitRegexMatches(str, regexPattern, keepDelimRegexPattern));
}

export function splitStringsForBpe(
  // CG305: Special tokens are optional in the public tokenizer helper.
  //@cg-expect-error
  inputs: Tensor, unsplittableTokens?: string[]): Tensor[] {

  // We need to recreate the exact behavior of token presplitting in the
  // original gpt2 implementation which uses a lookahead. We are using an
  // alternative by inserting a special token "६" before leading space of
  // non-space characters and after the trailing space, e.g.,
  // " tf" will be "६ tf".
  const pattern1 = new RegExp(`( )([^\s${SPECIAL_WHITESPACES}])`);
  const pattern2 = new RegExp(`(\s${SPECIAL_WHITESPACES})\$`);

  const inputsStr = (tensorToArr(inputs) as string[]).map(str =>
    str.replace(pattern1, `६$1$2`).replace(pattern2, `$1६`)
  );

  let alts: string[];
  let rawTokens: string[][];

  function escape(input: string): string {
    return input.replace(/[-\/\\^$*+?.()|[\]{}]/g, '\\$&');
  }

  // CG305: An omitted special-token list selects the normal splitting path.
  //@cg-expect-error
  if (unsplittableTokens && unsplittableTokens.length > 0) {
    alts = createAltsForUnsplittableTokens(unsplittableTokens);
    for (const [idx, token] of unsplittableTokens.entries()) {
      const alt = requiredElement(alts, idx);
      const escapedToken = escape(token);

      // CG305: The first special-token pass distinguishes uninitialised tokens from an already split array.
      //@cg-expect-error
      rawTokens = regexSplit(rawTokens !== undefined ?
        rawTokens : inputsStr, escapedToken, true);
      rawTokens = rawTokens.map(
        arr => arr.map(t => t.replace(new RegExp(escapedToken), alt)));
    }
  }
  // CG305: The initial normal split distinguishes an uninitialised token array.
  //@cg-expect-error
  rawTokens = regexSplit(rawTokens !== undefined ?
    rawTokens : inputsStr, SPLIT_PATTERN_1, true);
  // Second pass splits out the last whilespace char or "६".
  rawTokens  = regexSplit(rawTokens, SPLIT_PATTERN_2, true);

  // CG305: Only supplied special tokens require restoring their alternate representation.
  //@cg-expect-error
  if (unsplittableTokens && unsplittableTokens.length > 0) {
    // Replace special tokens alternate with originals.
    for (const [idx, token] of unsplittableTokens.entries()) {
      const alt = requiredElement(alts, idx);
      const escapedAlt = escape(alt);
      rawTokens = rawTokens.map(
        arr => arr.map(t => t.replace(new RegExp(escapedAlt), token)));
    }
  }

  return removeStringsFromInputs(rawTokens.map(tokens => tensor(tokens)), '६');
}
