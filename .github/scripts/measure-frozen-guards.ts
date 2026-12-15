import assert from 'node:assert/strict';
import {execFileSync, spawnSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {appendFileSync, mkdirSync, readFileSync, writeFileSync} from 'node:fs';
import path from 'node:path';
import {loadProject} from '../../vendor/code-guards/src/project';

interface Directive {
  file: string;
  directiveLine: number;
  targetLine: number;
  kind: string;
}

interface Finding {
  code: string;
  location: {file: string; line: number};
}

function neutralise(source: string, file: string) {
  const parts = source.split(/(\r\n|\n|\r)/);
  const directives: Directive[] = [];
  for (let i = 0; i < parts.length; i += 2) {
    const line = parts[i] ?? '';
    const match = /^\s*\/\/@cg-(ignore|expect-error|expect-warning)\s*$/.exec(line);
    if (match === null) continue;
    const kind = match[1] ?? '';
    directives.push({file, directiveLine: i / 2 + 1, targetLine: i / 2 + 2, kind});
    parts[i] = line.replace('//@cg-', '//#cg-');
  }
  const changed = parts.join('');
  assert.equal(Buffer.byteLength(changed), Buffer.byteLength(source));
  assert.equal(changed.length, source.length);
  return {changed, directives};
}

function git(...args: string[]): string {
  return execFileSync('git', args, {encoding: 'utf8', maxBuffer: 128 * 1024 * 1024});
}

function verifyFinding(value: unknown): value is Finding {
  if (typeof value !== 'object' || value === null ||
      !('code' in value) || typeof value.code !== 'string' ||
      !('location' in value)) return false;
  const loc = value.location;
  return typeof loc === 'object' && loc !== null &&
      'file' in loc && typeof loc.file === 'string' &&
      'line' in loc && typeof loc.line === 'number' && Number.isInteger(loc.line);
}

function main(): void {
  const fixture = 'const a = "//@cg-ignore";\r\n  //@cg-expect-error\r\nlet b = 1;\n//@cg-ignore\rlet c = 2;\n//@cg-expect-warning\nlet d = 3;';
  const checked = neutralise(fixture, 'fixture.ts');
  assert.deepEqual(checked.directives.map(d => [d.directiveLine, d.targetLine, d.kind]),
      [[2, 3, 'expect-error'], [4, 5, 'ignore'], [6, 7, 'expect-warning']]);
  assert.equal(checked.changed, fixture.replace('//@cg-expect-error', '//#cg-expect-error')
      .replace('\n//@cg-ignore', '\n//#cg-ignore').replace('//@cg-expect-warning', '//#cg-expect-warning'));

  const root = process.cwd();
  const out = process.argv[2] ?? '';
  assert(out.length > 0, 'Output directory required');
  mkdirSync(out, {recursive: false});
  const candidate = git('rev-parse', 'HEAD').trim();
  const detector = git('-C', 'vendor/code-guards', 'rev-parse', 'HEAD').trim();
  assert.equal(candidate, process.env.GITHUB_SHA);
  assert.equal(detector, '56e2178628e53212709f275468d9b7e5fce94e5d');
  assert.equal(git('status', '--porcelain', '--untracked-files=no').trim(), '');
  const project = path.join(root, 'tsconfig.code-guards.json');
  const files = () => loadProject(project).files.map(f => path.relative(root, f.fileName).replace(/\\/g, '/')).sort();
  const before = files();
  assert(before.length > 0);
  const tracked = new Set(git('ls-files', '-z').split('\0'));
  const inventory: Directive[] = [];
  const changes: {file: string; source: Buffer; changed: string}[] = [];
  for (const file of before) {
    assert(tracked.has(file), 'Project file is not tracked: ' + file);
    const bytes = readFileSync(file);
    const source = bytes.toString('utf8');
    assert(Buffer.from(source).equals(bytes), 'Source is not UTF-8: ' + file);
    const result = neutralise(source, file);
    if (result.directives.length === 0) continue;
    inventory.push(...result.directives);
    changes.push({file, source: bytes, changed: result.changed});
  }

  function save(name: string, data: unknown): void {
    writeFileSync(path.join(out, name), JSON.stringify(data, null, 2) + '\n');
  }

  function measure(guard: string, name: string): Finding[] {
    const result = spawnSync('bun', ['vendor/code-guards/src/cli.ts', guard,
      '--project', 'tsconfig.code-guards.json', '--strict', '--include-tests',
      '--offline', '--progress', '--format', 'json'], {
      encoding: 'utf8', maxBuffer: 128 * 1024 * 1024, stdio: ['ignore', 'pipe', 'inherit']
    });
    if (result.error) throw result.error;
    assert(result.status === 0 || result.status === 1, 'Detector execution failed: ' + result.status);
    writeFileSync(path.join(out, name), result.stdout);
    const parsed: unknown = JSON.parse(result.stdout);
    if (!Array.isArray(parsed) || !parsed.every(verifyFinding)) {
      throw new Error('Invalid detector report: ' + name);
    }
    return parsed.filter(verifyFinding);
  }

  save('directive-inventory.json', inventory);
  const ordinary = measure('type-assertions', 'ordinary-type-assertions.json');
  let raw: Finding[];
  let nested: Finding[];
  try {
    for (const change of changes) writeFileSync(change.file, change.changed);
    assert.deepEqual(files(), before, 'Project file set changed');
    raw = measure('type-assertions', 'raw-type-assertions.json');
    nested = measure('no-nested-if', 'raw-nested-conditions.json');
  } finally {
    for (const change of changes) writeFileSync(change.file, change.source);
  }
  assert.equal(git('status', '--porcelain', '--untracked-files=no').trim(), '');
  const byLocation = new Map(inventory.map(d => [d.file + ':' + d.targetLine, d]));
  const key = (f: Finding) => path.relative(root, path.resolve(root, f.location.file)).replace(/\\/g, '/') + ':' + f.location.line;
  const mapped = raw.filter(f => f.code === 'CG305').map(f => ({
    ...f, directive: byLocation.get(key(f)) ?? null
  }));
  const counts = new Map<string, number>();
  for (const f of mapped) counts.set(f.location.file, (counts.get(f.location.file) ?? 0) + 1);
  save('raw-cg305-mapped.json', mapped);
  const summary = {
    candidate, detector, projectFiles: before.length,
    projectFileSetSha256: createHash('sha256').update(before.join('\n')).digest('hex'),
    directives: inventory.length, neutralisedFiles: changes.length,
    ordinaryCG305: ordinary.filter(f => f.code === 'CG305').length,
    ordinaryCG327: ordinary.filter(f => f.code === 'CG327').length,
    rawCG305: mapped.length,
    rawCG305OnDirective: mapped.filter(f => f.directive !== null).length,
    rawCG305Unmapped: mapped.filter(f => f.directive === null).length,
    rawCG001: nested.filter(f => f.code === 'CG001').length,
    topFiles: [...counts].sort((a, b) => b[1] - a[1])
  };
  save('summary.json', summary);
  console.log(JSON.stringify(summary, null, 2));
  if (process.env.GITHUB_STEP_SUMMARY) {
    appendFileSync(process.env.GITHUB_STEP_SUMMARY, '## Frozen detector measurement\n\n' +
      '| Metric | Findings |\n|---|---:|\n' +
      '| Visible CG305 | ' + summary.ordinaryCG305 + ' |\n' +
      '| Raw CG305 | ' + summary.rawCG305 + ' |\n' +
      '| Raw CG001 | ' + summary.rawCG001 + ' |\n' +
      '| Unmatched expectations (CG327) | ' + summary.ordinaryCG327 + ' |\n');
  }
}

main();
