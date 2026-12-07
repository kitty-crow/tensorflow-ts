import {execFileSync} from 'node:child_process';
import {appendFileSync} from 'node:fs';
import path from 'node:path';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';

// Audit the pinned detector's project and traversal semantics before suppression,
// without applying its expectation or ignore filters or changing the checkout.
const [directory, baseline, candidate] = process.argv.slice(2);
const sha = /^[0-9a-f]{40}$/;
if (!directory || !sha.test(baseline ?? '') || !sha.test(candidate ?? '')) {
  throw new Error('Usage: audit-cg001.mjs <checkout> <baseline SHA> <candidate SHA>');
}
const root = path.resolve(directory);
const git = (...args) => execFileSync('git', ['-C', root, ...args], {
  encoding: 'utf8', maxBuffer: 64 * 1024 * 1024
});
if (git('rev-parse', 'HEAD').trim() !== candidate ||
    git('rev-parse', baseline).trim() !== baseline) {
  throw new Error('CG001 audit revision mismatch');
}
const detector = path.join(root, 'vendor', 'code-guards');
const require = createRequire(path.join(detector, 'package.json'));
const ts = require('typescript');
const {loadProject, isVendoredPath, vendoredPaths} = await import(
  pathToFileURL(path.join(detector, 'src', 'project.ts')).href);
const current = loadProject(path.join(root, 'tsconfig.code-guards.json'));
const relative = name => path.relative(root, name).split(path.sep).join('/');
const key = name => {
  const absolute = path.resolve(name);
  return ts.sys.useCaseSensitiveFileNames ? absolute : absolute.toLowerCase();
};
const directives = /^\s*\/\/@cg-(ignore|expect-error|expect-warning)\s*$/;
function audit(files) {
  const findings = [];
  for (const file of files) {
    const lines = file.text.split(/\r\n|\n|\r/);
    function visit(node, depth) {
      if (ts.isFunctionLike(node)) {
        ts.forEachChild(node, child => visit(child, 0));
        return;
      }
      const isIf = ts.isIfStatement(node);
      if (isIf && depth > 0) {
        const pos = file.getLineAndCharacterOfPosition(node.getStart(file));
        const directive = directives.exec(lines[pos.line - 1] ?? '');
        findings.push({file: relative(file.fileName), line: pos.line + 1,
          column: pos.character + 1, condition: node.expression.getText(file),
          suppression: directive?.[1] ?? null});
      }
      ts.forEachChild(node, child => visit(child, isIf ? depth + 1 : depth));
    }
    visit(file, 0);
  }
  return {files: files.length, raw: findings.length,
    ignored: findings.filter(f => f.suppression === 'ignore').length,
    expected: findings.filter(f => f.suppression?.startsWith('expect-')).length,
    visible: findings.filter(f => f.suppression === null).length, findings};
}
// The baseline overlay is valid only for modifications of existing TS sources.
// Both revisions use the same configuration and dependency filesystem; changed
// baseline source blobs are read directly from Git, never written to the checkout.
const changed = git('diff', '--name-status', '--no-renames', '-z', baseline, candidate)
  .split('\0').filter(Boolean);
const blobs = new Map();
for (let i = 0; i < changed.length; i += 2) {
  const [status, file] = changed.slice(i, i + 2);
  if (status !== 'M' || !file?.endsWith('.ts') || file.endsWith('.d.ts')) {
    throw new Error('CG001 baseline overlay requires modified TS files only: ' + status + ' ' + file);
  }
  blobs.set(key(path.join(root, file)), git('show', baseline + ':' + file));
}
const options = current.program.getCompilerOptions();
const host = ts.createCompilerHost(options, true);
const getSourceFile = host.getSourceFile.bind(host);
const readFile = host.readFile.bind(host);
host.readFile = file => blobs.has(key(file)) ? blobs.get(key(file)) : readFile(file);
host.getSourceFile = (file, languageVersion, onError, shouldCreateNewSourceFile) =>
  blobs.has(key(file)) ? ts.createSourceFile(file, blobs.get(key(file)), languageVersion, true) :
    getSourceFile(file, languageVersion, onError, shouldCreateNewSourceFile);
const previous = ts.createProgram({rootNames: current.program.getRootFileNames(), options, host});
const vendors = vendoredPaths(root);
const baselineFiles = previous.getSourceFiles().filter(file => {
  const rel = path.relative(root, file.fileName);
  return !file.isDeclarationFile && !file.fileName.split(/[\\/]/).includes('node_modules') &&
    !isVendoredPath(root, file.fileName, vendors) && rel !== '..' &&
    !rel.startsWith('..' + path.sep) && !path.isAbsolute(rel);
});
const names = files => files.map(file => relative(file.fileName)).sort().join('\n');
if (names(baselineFiles) !== names(current.files)) {
  throw new Error('CG001 audit baseline and candidate project file sets differ');
}
const before = audit(baselineFiles);
const after = audit(current.files);
console.log(JSON.stringify({baseline, candidate, before, after}, null, 2));
const row = (revision, result) => '| ' + [
  revision, result.files, result.raw, result.expected, result.ignored, result.visible
].join(' | ') + ' |';
const summary = [
  '## Raw CG001 audit (before suppression)', '',
  '| Revision | Project files | Raw | Expected | Ignored | Visible |',
  '| --- | ---: | ---: | ---: | ---: | ---: |',
  row(baseline, before), row(candidate, after), ''
].join('\n');
if (process.env.GITHUB_STEP_SUMMARY) appendFileSync(process.env.GITHUB_STEP_SUMMARY, summary);
if (after.expected + after.ignored > 0) {
  console.error('CG001 audit failed: nested conditional findings must not be suppressed. See exact locations above.');
  process.exitCode = 1;
}
