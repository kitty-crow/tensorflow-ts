/**
 * @license
 * Copyright 2022 Google LLC
 *
 * Use of this source code is governed by an MIT-style
 * license that can be found in the LICENSE file or at
 * https://opensource.org/licenses/MIT.
 * =============================================================================
 */
/**
 * LruCache: A mapping from the String to T. If the number of the entries is
 * exceeding the `maxEntries`, the LruCache will delete the least recently
 * used entry.
 */

export class LruCache<T> {
  private cache: Map<string, {value: T}>;
  private maxEntries: number;

  constructor(maxEntries: number = 100) {
    this.maxEntries = maxEntries || 100;
    this.cache = new Map<string, {value: T}>();
  }

  /**
   * Get the entry for the key and mark it as used recently.
   */
  // CG305: Cache misses intentionally return undefined, not null, to retain the Map-like contract.
  //@cg-expect-error
  public get(key: string): T|undefined {
    const entry = this.cache.get(key) ?? null;
    if (entry === null) {
      // CG305: Return the actual missing cache value; a stored null remains distinct.
      //@cg-expect-error
      return undefined;
    }
    this.cache.delete(key);
    this.cache.set(key, entry);
    return entry.value;
  }

  /**
   * Put the entry into the cache. If the key already existed, mark the key as
   * used recently.
   */
  public put(key: string, value: T): void {
    const alreadyPresent = this.cache.has(key);
    if (alreadyPresent) {
      this.cache.delete(key);
    }
    if (!alreadyPresent && this.cache.size >= this.maxEntries) {
      this.evictOldest();
    }
    this.cache.set(key, {value});
  }

  /** Evict the oldest present key without using an unchecked iterator result. */
  private evictOldest(): void {
    for (const key of this.cache.keys()) {
      this.cache.delete(key);
      break;
    }
  }

  /**
   * Get the MaxEntries of the cache.
   */
  public getMaxEntries(): number {
    return this.maxEntries;
  }

  /**
   * Set the MaxEntries of the cache. If the maxEntries is decreased, reduce
   * entries in the cache.
   */
  public setMaxEntries(maxEntries: number): void {
    if (maxEntries < 0) {
      throw new Error(
          `The maxEntries of LRU caches must be at least 0, but got ${
              maxEntries}.`);
    }

    if (this.maxEntries > maxEntries) {
      for (let i = 0; i < this.maxEntries - maxEntries; i++) {
        this.evictOldest();
      }
    }

    this.maxEntries = maxEntries;
  }
}
