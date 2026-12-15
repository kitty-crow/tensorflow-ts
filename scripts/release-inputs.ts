// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// =============================================================================

/** Validate untyped JSON and argparse values before release or build actions. */
// CG305: The record predicate accepts arbitrary external input and narrows it only after runtime validation.
//@cg-expect-error
function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

// CG305: Release arguments may contain arbitrary external data; the returned dynamic record requires per-field validation.
//@cg-expect-error
export function requireRecord(value: unknown, description: string): Record<string, unknown> {
  if (!isRecord(value)) {
    throw new Error(`Expected an object for ${description}`);
  }
  return value;
}

// CG305: String validation must accept arbitrary input to reject non-string arguments.
//@cg-expect-error
export function requireString(value: unknown, description: string): string {
  if (typeof value !== 'string') {
    throw new Error(`Expected a string for ${description}`);
  }
  return value;
}

// CG305: Boolean validation must accept arbitrary input to reject non-boolean arguments.
//@cg-expect-error
export function requireBoolean(value: unknown, description: string): boolean {
  if (typeof value !== 'boolean') {
    throw new Error(`Expected a boolean for ${description}`);
  }
  return value;
}

// CG305: An optional external string can be absent or arbitrary input; validate supplied values.
//@cg-expect-error
export function optionalString(value: unknown, description: string): string|null {
  if (value == null) {
    return null;
  }
  return requireString(value, description);
}

// CG305: String-list validation must accept arbitrary external input before inspecting elements.
//@cg-expect-error
export function requireStringArray(value: unknown, description: string): string[] {
  // CG305: Array.isArray exposes any[] for untrusted inputs; every element is checked for string type.
  //@cg-expect-error
  if (!Array.isArray(value) || !value.every(item => typeof item === 'string')) {
    throw new Error(`Expected an array of strings for ${description}`);
  }
  return value;
}

export function requiredEntry<T>(values: readonly T[], index: number, description: string): T {
  const value = values[index] ?? null;
  if (value == null) {
    throw new Error(`Missing ${description} at index ${index}`);
  }
  return value;
}

export interface PackageManifest {
  name: string|null;
  version: string|null;
  private: boolean;
  dependencies: Record<string, string>;
  peerDependencies: Record<string, string>;
  devDependencies: Record<string, string>;
}

/** Select an own dependency version in the release tool's established order. */
export function findDependencyVersion(
    manifest: PackageManifest, name: string): string|null {
  for (const versions of [
    manifest.dependencies, manifest.peerDependencies, manifest.devDependencies
  ]) {
    if ((Object.getOwnPropertyDescriptor(versions, name) ?? null) === null) {
      continue;
    }
    const version = versions[name] ?? null;
    if (version !== null) {
      return version;
    }
  }
  return null;
}

/** Replace matching JSON entries literally, preserving the existing layout. */
export function replaceDependencyVersion(
    text: string, name: string, version: string, replacement: string): string {
  const key = JSON.stringify(name);
  const before = `${key}: ${JSON.stringify(version)}`;
  const after = `${key}: ${JSON.stringify(replacement)}`;
  return text.split(before).join(after);
}

// CG305: Dependency maps originate in untyped manifest data and are checked before conversion.
//@cg-expect-error
function dependencyRecord(value: unknown, description: string): Record<string, string> {
  if (value == null) {
    return {};
  }
  // CG305: The manifest dependency record is dynamically keyed and values remain untrusted until validated.
  //@cg-expect-error
  const record = requireRecord(value, description);
  // CG305: Object.entries exposes unvalidated dependency versions; requireString checks each version.
  //@cg-expect-error
  return Object.fromEntries(Object.entries(record).map(([name, version]) =>
      [name, requireString(version, `${description}.${name}`)] as const));
}

export function parsePackageManifest(text: string): PackageManifest {
  // CG305: The native JSON parser returns arbitrary data; validate before using manifest fields.
  //@cg-expect-error
  const raw: unknown = JSON.parse(text);
  // CG305: Manifest fields remain unknown after checking object shape; each field is validated separately.
  //@cg-expect-error
  const record = requireRecord(raw, 'package manifest');
  return {
    // CG305: A manifest name originates in unvalidated JSON and may be absent.
    //@cg-expect-error
    name: optionalString(record.name, 'package name'),
    // CG305: A manifest version originates in unvalidated JSON and may be absent.
    //@cg-expect-error
    version: optionalString(record.version, 'package version'),
    // CG305: The private flag is optional external input; supplied values must be boolean.
    //@cg-expect-error
    private: record.private == null ? false : requireBoolean(record.private, 'package private flag'),
    // CG305: Dependencies are untrusted external values until dependencyRecord validates them.
    //@cg-expect-error
    dependencies: dependencyRecord(record.dependencies, 'dependencies'),
    // CG305: Peer dependencies are untrusted external values until dependencyRecord validates them.
    //@cg-expect-error
    peerDependencies: dependencyRecord(record.peerDependencies, 'peerDependencies'),
    // CG305: Development dependencies are untrusted external values until dependencyRecord validates them.
    //@cg-expect-error
    devDependencies: dependencyRecord(record.devDependencies, 'devDependencies')
  };
}

export function parseVersionList(text: string): string[] {
  // CG305: Published version JSON is untyped until requireStringArray validates every entry.
  //@cg-expect-error
  const raw: unknown = JSON.parse(text);
  return requireStringArray(raw, 'published versions');
}


/** Argparse's documented result is a namespace object; each field is still
 * validated according to the release command's actual argument schema.
 */
export interface ReleaseArgumentParser {
  parseArgs(args: string[]): object;
}

export function parseReleaseArguments(parser: ReleaseArgumentParser,
    description: string, argv = process.argv.slice(2)) {
  const namespace = parser.parseArgs(argv);
  if (namespace == null || typeof namespace !== 'object' || Array.isArray(namespace)) {
    throw new Error(`Expected an object for ${description}`);
  }
  // Only own namespace fields are eligible. Validate each field
  // without reading unrelated values or modifying the parser's object.
  const readField = (key: string): {}|null => {
    if ((Object.getOwnPropertyDescriptor(namespace, key) ?? null) == null) {
      return null;
    }
    // CG305: Reflect.get is dynamically typed; the reader methods validate the non-null field.
    //@cg-expect-error
    const field: {}|null = Reflect.get(namespace, key) ?? null;
    return field;
  };
  return {
    boolean(key: string, label: string): boolean {
      return requireBoolean(readField(key), label);
    },
    string(key: string, label: string): string {
      return requireString(readField(key), label);
    },
    optionalString(key: string, label: string): string|null {
      return optionalString(readField(key), label);
    },
    strings(key: string, label: string): string[] {
      return requireStringArray(readField(key), label);
    }
  };
}
