import {findDependencyVersion, replaceDependencyVersion, parsePackageManifest, parseReleaseArguments, parseVersionList, requireBoolean, requireRecord, requireStringArray, requiredEntry} from './release-inputs';
import {ensureReleaseDirectory, updateTFJSDependencyVersions} from './release-util';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

describe('release input validation', () => {
  it('reads dependency maps without losing valid versions', () => {
    const manifest = parsePackageManifest('{"name":"a","version":"1.2.3","dependencies":{"b":"^2.0.0"}}');
    expect(manifest.version).toBe('1.2.3');
    expect(manifest.dependencies).toEqual({b: '^2.0.0'});
    expect(manifest.peerDependencies).toEqual({});
    expect(manifest.private).toBeFalse();
  });

  it('selects dependency versions by precedence and ignores inherited keys', () => {
    const manifest = parsePackageManifest(JSON.stringify({
      dependencies: {'@tensorflow/core': '', 'shared': '^1.0.0'},
      peerDependencies: {'@tensorflow/core': '^2.0.0', 'peer': '~2.0.0'},
      devDependencies: {'@tensorflow/core': '^3.0.0', 'peer': '3.0.0', 'dev': '4.0.0'}
    }));
    expect(findDependencyVersion(manifest, '@tensorflow/core')).toBe('');
    expect(findDependencyVersion(manifest, 'shared')).toBe('^1.0.0');
    expect(findDependencyVersion(manifest, 'peer')).toBe('~2.0.0');
    expect(findDependencyVersion(manifest, 'dev')).toBe('4.0.0');
    expect(findDependencyVersion(manifest, 'missing')).toBeNull();
    expect(findDependencyVersion(manifest, 'toString')).toBeNull();
    expect(findDependencyVersion(manifest, 'constructor')).toBeNull();
  });

  it('replaces caret ranges and link paths literally without changing other entries', () => {
    const text = JSON.stringify({
      dependencies: {'@tensorflow/core': '^1.2.3', 'other': '^1.2.3'},
      peerDependencies: {'@tensorflow/core': '^1.2.3'},
      devDependencies: {'@tensorflow/local': 'link:../local[1]'}
    }, null, 2);
    const updated = replaceDependencyVersion(
        text, '@tensorflow/core', '^1.2.3', '^2.0.0');
    const manifest = parsePackageManifest(updated);
    expect(manifest.dependencies).toEqual({
      '@tensorflow/core': '^2.0.0', 'other': '^1.2.3'
    });
    expect(manifest.peerDependencies).toEqual({'@tensorflow/core': '^2.0.0'});
    const released = updateTFJSDependencyVersions(
        updated, new Map([['local', '3.0.0']]));
    expect(parsePackageManifest(released).devDependencies)
        .toEqual({'@tensorflow/local': '3.0.0'});
    const escaped = replaceDependencyVersion(updated, 'other', '^1.2.3', '  it('creates the release directory synchronously and accepts an existing directory', () => {');
    expect(parsePackageManifest(escaped).dependencies)
        .toEqual({'@tensorflow/core': '^2.0.0', 'other': '  it('creates the release directory synchronously and accepts an existing directory', () => {'});
  });

  it('creates the release directory synchronously and accepts an existing directory', () => {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'tfjs-release-fixture-'));
    try {
      const dir = path.join(root, 'new', 'checkout');
      ensureReleaseDirectory(dir);
      expect(fs.statSync(dir).isDirectory()).toBeTrue();
      const marker = path.join(dir, 'marker');
      fs.writeFileSync(marker, 'preserved');
      ensureReleaseDirectory(dir);
      expect(fs.readFileSync(marker, 'utf8')).toBe('preserved');
    } finally {
      fs.rmSync(root, {recursive: true, force: true});
    }
  });

  it('keeps the directory failure diagnostic and exit status', () => {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'tfjs-release-fixture-'));
    try {
      const file = path.join(root, 'not-a-directory');
      fs.writeFileSync(file, 'fixture');
      const log = spyOn(console, 'log');
      const exit = spyOn(process, 'exit').and.callFake(() => {
        throw new Error('test exit');
      });
      expect(() => ensureReleaseDirectory(file)).toThrowError('test exit');
      expect(log).toHaveBeenCalledWith('Error creating temp dir', file);
      expect(exit).toHaveBeenCalledWith(1);
    } finally {
      fs.rmSync(root, {recursive: true, force: true});
    }
  });

  it('rejects malformed package dependencies and command arguments', () => {
    expect(() => parsePackageManifest('{"dependencies":{"b":12}}')).toThrowError('Expected a string for dependencies.b');
    expect(() => requireBoolean('false', 'dry')).toThrowError('Expected a boolean for dry');
    expect(() => requireStringArray(['a', 1], 'packages')).toThrowError('Expected an array of strings for packages');
    // CG305: The invalid array fixture must exercise the record validator's rejection.
    //@cg-expect-error
    expect(() => {requireRecord([], 'arguments');}).toThrowError('Expected an object for arguments');
  });

  it('checks published versions and required selections', () => {
    expect(parseVersionList('["1.0.0","2.0.0"]')).toEqual(['1.0.0', '2.0.0']);
    expect(() => parseVersionList('null')).toThrowError('Expected an array of strings for published versions');
    expect(() => requiredEntry([], 0, 'release unit')).toThrowError('Missing release unit at index 0');
  });
});


describe('typed release argument readers', () => {
  it('forwards argv, checks required types and retains optional values', () => {
    const argv = ['--dry'];
    const raw = parseReleaseArguments({parseArgs(args: string[]) {
      expect(args).toBe(argv);
      return {dry: true, name: '', packages: ['core'], malformed: 1};
    }}, 'fixture', argv);
    expect(raw.boolean('dry', 'dry')).toBeTrue();
    expect(raw.string('name', 'name')).toBe('');
    expect(raw.strings('packages', 'packages')).toEqual(['core']);
    expect(raw.optionalString('missing', 'missing')).toBeNull();
    expect(() => raw.string('malformed', 'malformed')).toThrowError('Expected a string for malformed');
    expect(() => raw.boolean('missing', 'missing')).toThrowError('Expected a boolean for missing');
  });
});
