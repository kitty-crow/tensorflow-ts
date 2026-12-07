/**
 * @license
 * Copyright 2019 Google LLC
 *
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 * =============================================================================
 */

/** Utility functions related to user-defined metadata. */

// Maximum recommended serialized size for user-defined metadata.
// Beyond this limit, a warning message will be printed during model loading and
// saving.
export const MAX_USER_DEFINED_METADATA_SERIALIZED_LENGTH = 1 * 1024 * 1024;

/**
 * Check validity of user-defined metadata.
 *
 * @param userDefinedMetadata
 * @param modelName Name of the model that the user-defined metadata belongs to.
 *   Used during construction of error messages.
 * @param checkSize Whether to check the size of the metadata is under
 *   recommended limit. Default: `false`. If `true`, will try stringify the
 *   JSON object and print a console warning if the serialzied size is above the
 *   limit.
 * @throws Error if `userDefinedMetadata` is not a plain JSON object.
 */
export function checkUserDefinedMetadata(
    userDefinedMetadata: {}, modelName: string, checkSize = false): void {
  if (userDefinedMetadata == null ||
      typeof userDefinedMetadata !== 'object' ||
      Reflect.getPrototypeOf(userDefinedMetadata) !== Object.prototype ||
      !plainObjectCheck(userDefinedMetadata)) {
    throw new Error(
        'User-defined metadata is expected to be a JSON object, but is not.');
  }

  if (!(checkSize)) return;
  {
    const out = JSON.stringify(userDefinedMetadata);
    if (out.length > MAX_USER_DEFINED_METADATA_SERIALIZED_LENGTH) {
      console.warn(
          `User-defined metadata of model "${modelName}" is too large in ` +
          `size (length=${out.length} when serialized). It is not ` +
          `recommended to store such large objects in user-defined metadata. ` +
          `Please make sure its serialized length is <= ` +
          `${MAX_USER_DEFINED_METADATA_SERIALIZED_LENGTH}.`);
    }
  }
}

/**
 * Check if an input is plain JSON object or any valid subfield of it.
 *
 * @param x The input to be checked.
 * @param assertObject Whether to assert `x` is a JSON object, i.e., reject
 *   cases of arrays and primitives.
 * @return Returns `true` if and only if `x` is a plain JSON object,
 *   a JSON-valid primitive including string, number, boolean and null,
 *   or an array of the said types.
 */
// CG305: This validation boundary accepts arbitrary external values, including invalid JSON values that must return false.
//@cg-expect-error
export function plainObjectCheck(x: unknown): boolean {
  if (x === null) {
    // Note: typeof null is 'object', and null is valid in JSON.
    return true;
  }
  if (typeof x !== 'object') {
    const xType = typeof x;
    return xType === 'string' || xType === 'number' || xType === 'boolean';
  }
  if (Reflect.getPrototypeOf(x) === Object.prototype) {
    // Object.keys yields string keys. Read each value only when visited:
    // later getters must not run after the first invalid value.
    // CG305: A property getter may return arbitrary values, which must be validated lazily in key order.
    //@cg-expect-error
    return Object.keys(x).every(key => plainObjectCheck(Reflect.get(x, key)));
  }
  if (!Array.isArray(x)) {
    return false;
  }
  // for...of deliberately visits sparse slots, which are not JSON values.
  // CG305: Array iteration can yield arbitrary values, including undefined for sparse slots or values from custom iterators.
  //@cg-expect-error
  for (const item of x) {
    if (!plainObjectCheck(item)) {
      return false;
    }
  }
  return true;
}
