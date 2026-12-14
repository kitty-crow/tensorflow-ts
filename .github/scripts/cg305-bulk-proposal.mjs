import {readFileSync, writeFileSync} from 'node:fs';
import path from 'node:path';
import {createRequire} from 'node:module';
import {execFileSync} from 'node:child_process';
import {pathToFileURL} from 'node:url';

const [directory, reportPath, manifestPath] = process.argv.slice(2);
const root = path.resolve(directory);
const report = JSON.parse(readFileSync(reportPath, 'utf8'));
const findings = report.filter(f => f.code === 'CG305');
if (findings.length !== 895) throw new Error('Unexpected exact-source finding count: ' + findings.length);
const require = createRequire(path.join(root, 'vendor/code-guards/package.json'));
const ts = require('typescript');
const {loadProject} = await import(pathToFileURL(path.join(root, 'vendor/code-guards/src/project.ts')).href);
const base = loadProject(path.join(root, 'tsconfig.code-guards.json'));
const program = ts.createProgram({rootNames:base.program.getRootFileNames(),options:{
  ...base.program.getCompilerOptions(),strictNullChecks:true,noUncheckedIndexedAccess:true,noImplicitAny:true,useUnknownInCatchVariables:true
}});
const checker=program.getTypeChecker();
const forbidden=ts.TypeFlags.Any|ts.TypeFlags.Unknown|ts.TypeFlags.Undefined;
function loose(t, seen=new Set()) {
  if (seen.has(t)) return 0;
  seen.add(t);
  const args=t.isUnionOrIntersection()?t.types:
    t.flags&ts.TypeFlags.Object && t.objectFlags&ts.ObjectFlags.Reference?checker.getTypeArguments(t):t.aliasTypeArguments??[];
  return args.reduce((flags,x)=>flags|loose(x,seen),t.flags&forbidden);
}
const type=n=>checker.getTypeAtLocation(n);
const hasNull=t=>t.isUnion()?t.types.some(hasNull):Boolean(t.flags&ts.TypeFlags.Null);
const editsByFile=new Map();
const categories={};
const counted=new Set();
const byFile=new Map();
for(const f of findings) {
  const key=f.location.file;
  if(!byFile.has(key))byFile.set(key,[]);
  byFile.get(key).push(f);
}
function add(file,start,end,replacement,category,covered=[]) {
  if(!editsByFile.has(file))editsByFile.set(file,[]);
  const list=editsByFile.get(file);
  if(list.some(e=>start<e.end&&end>e.start)) return false;
  const sf=program.getSourceFile(path.join(root,file));
  const old=sf.text.slice(start,end);
  if(old===replacement)return false;
  list.push({start,end,old,replacement,category});
  categories[category]=(categories[category]??0)+1;
  for(const f of covered)counted.add(f);
  return true;
}
function nodeEdit(file,sf,n,replacement,category,covered) {
  return add(file,n.getStart(sf),n.getEnd(),replacement,category,covered);
}
function isTest(file){return /(?:_test|\.test|\.spec)\.ts$/.test(file);}
function safePresent(n) {const t=type(n);return !loose(t)&&!hasNull(t)&&!(t.flags&(ts.TypeFlags.Void|ts.TypeFlags.Never));}
function errorConstructor(n) {
  return ts.isIdentifier(n)&&['Error','TypeError','RangeError','ReferenceError','SyntaxError','URIError','EvalError'].includes(n.text);
}
function errorValue(n) {
  if (!safePresent(n)) return false;
  const t=type(n);
  const name=checker.getPropertyOfType(t,'name'), message=checker.getPropertyOfType(t,'message');
  // Only Error subclasses, not arbitrary objects with name and message.
  if (!name||!message) return false;
  const queue=[t],seen=new Set();
  while(queue.length){
    const cur=queue.pop();if(seen.has(cur))continue;seen.add(cur);
    if(cur.symbol?.name==='Error')return true;
    if(cur.isClassOrInterface())queue.push(...checker.getBaseTypes(cur));
  }
  return false;
}
const imports=new Set();
const rejectionImports=new Set();
let needRejectedError=false;
function useFixture(file){imports.add(file);return 'fixtureChecks';}
function fileFindingsIn(file,sf,n){return (byFile.get(file)??[]).filter(f=>{const pos=sf.getPositionOfLineAndCharacter(f.location.line-1,f.location.column-1);return pos>=n.getStart(sf)&&pos<n.getEnd();});}
function ownDescriptor(n) {return ts.isCallExpression(n)&&ts.isPropertyAccessExpression(n.expression)&&n.expression.expression.getText()==='Object'&&n.expression.name.text==='getOwnPropertyDescriptor';}
function expectCall(n){return ts.isCallExpression(n)&&ts.isIdentifier(n.expression)&&n.expression.text==='expect'&&n.arguments.length===1;}
function fixtureRead(file,sf,n) {
  const t=type(n);
  if(loose(t)!==ts.TypeFlags.Undefined||!(t.isUnion()&&t.types.some(m=>m.flags&ts.TypeFlags.Undefined)))return null;
  // A proven, expected-present test fixture should fail at the exact missing access.
  if(ts.isElementAccessExpression(n)&&!loose(type(n.expression))&&n.argumentExpression&&safePresent(n.argumentExpression)) {
    const receiver=n.expression.getText(sf),key=n.argumentExpression.getText(sf);
    const kt=type(n.argumentExpression);
    if(kt.flags&ts.TypeFlags.NumberLike) {
      const length=checker.getPropertyOfType(type(n.expression),'length');
      if(length)return useFixture(file)+'.requiredTestElement('+receiver+', '+key+')';
    }
    return useFixture(file)+'.requiredTestProperty('+receiver+', '+key+')';
  }
  if(ts.isPropertyAccessExpression(n)&&!loose(type(n.expression))&&!n.questionDotToken) {
    return useFixture(file)+'.requiredTestProperty('+n.expression.getText(sf)+', '+JSON.stringify(n.name.text)+')';
  }
  // An optional method result has an explicit absence alternative for a test
  // that asserts a non-null value; null cannot accidentally satisfy that check.
  if(ts.isCallExpression(n))return '('+n.getText(sf)+' ?? null)';
  return null;
}
for(const [file,items] of byFile) {
  const sf=program.getSourceFile(path.join(root,file));
  if(!sf)throw new Error('Missing project source '+file);
  const starts=new Set(items.map(f=>sf.getPositionOfLineAndCharacter(f.location.line-1,f.location.column-1)));
  function flagged(n){return starts.has(n.getStart(sf));}
  function visit(n) {
    if(isTest(file)&&ts.isCallExpression(n)&&ts.isPropertyAccessExpression(n.expression)) {
      const name=n.expression.name.text, receiver=n.expression.expression;
      // Await the existing promise and assert the runtime-checked Error message,
      // constructor or equality. No assertion about an unchecked rejection type.
      if(ts.isCallExpression(receiver)&&ts.isIdentifier(receiver.expression)&&receiver.expression.text==='expectAsync'&&receiver.arguments.length===1&&flagged(receiver)&&ts.isAwaitExpression(n.parent)&&n.parent.expression===n) {
        const promise=receiver.arguments[0].getText(sf);
        const args=n.arguments;
        let replacement=null;
        if(name==='toBeRejectedWithError'&&args.length===1) {
          const expected=args[0], et=type(expected);
          if(et.flags&ts.TypeFlags.StringLike) replacement='expect(await fixtureChecks.rejectedErrorMessage('+promise+')).toBe('+expected.getText(sf)+')';
          else if(ts.isRegularExpressionLiteral(expected)||checker.typeToString(et)==='RegExp')replacement='expect(await fixtureChecks.rejectedErrorMessage('+promise+')).toMatch('+expected.getText(sf)+')';
          else if(errorConstructor(expected)){replacement='expect((await fixtureChecks.rejectedError('+promise+')) instanceof '+expected.getText(sf)+').toBeTrue()';needRejectedError=true;}
        }
        if(name==='toBeRejectedWithError'&&args.length===0) {
          replacement='expect(await fixtureChecks.rejectedError('+promise+')).toBeInstanceOf(Error)';needRejectedError=true;
        }
        if(name==='toBeRejectedWith'&&args.length===1&&errorValue(args[0])) {
          replacement='expect(await fixtureChecks.rejectedError('+promise+')).toEqual('+args[0].getText(sf)+')';needRejectedError=true;
        }
        if(replacement&&nodeEdit(file,sf,n.parent,replacement,'checked rejection assertion',fileFindingsIn(file,sf,n.parent))){imports.add(file);rejectionImports.add(file);return;}
      }
      if(expectCall(receiver)) {
        const actual=receiver.arguments[0];
        const arg=n.arguments[0];
        const expectedPresent=arg&&safePresent(arg);
        const checkMatchers=new Set(['toBe','toEqual','toBeCloseTo','toBeGreaterThan','toBeGreaterThanOrEqual','toBeLessThan','toBeLessThanOrEqual','toContain','toMatch']);
        const boolMatchers=new Set(['toBeTrue','toBeFalse']);
        if(ownDescriptor(actual)&&flagged(actual)) {
          // Native descriptors are object-or-undefined, never null.
          if(name==='toBeUndefined'&&n.arguments.length===0) {
            if(nodeEdit(file,sf,n,'expect('+actual.getText(sf)+' ?? null).toBeNull()','descriptor absence assertion',fileFindingsIn(file,sf,n)))return;
          }
          if((name==='toEqual'||name==='toBe')&&arg&&(ownDescriptor(arg)||expectedPresent)) {
            const expected=ownDescriptor(arg)?'('+arg.getText(sf)+' ?? null)':arg.getText(sf);
            if(nodeEdit(file,sf,n,'expect('+actual.getText(sf)+' ?? null).'+name+'('+expected+')','descriptor presence comparison',fileFindingsIn(file,sf,n)))return;
          }
          if(name==='toBeDefined'&&n.arguments.length===0) {
            if(nodeEdit(file,sf,n,'expect('+actual.getText(sf)+' ?? null).not.toBeNull()','descriptor presence assertion',fileFindingsIn(file,sf,n)))return;
          }
        }
        if(flagged(actual)&&((checkMatchers.has(name)&&expectedPresent)||boolMatchers.has(name))) {
          const replacement=fixtureRead(file,sf,actual);
          if(replacement&&nodeEdit(file,sf,actual,replacement,'required test fixture',fileFindingsIn(file,sf,receiver)))return;
        }
        if((name==='toBe'||name==='toEqual')&&arg&&ts.isIdentifier(arg)&&arg.text==='undefined'&&flagged(arg)) {
          if(nodeEdit(file,sf,n,receiver.getText(sf)+'.toBeUndefined()','explicit missing-value assertion',[...fileFindingsIn(file,sf,arg)]))return;
        }
      }
      // A fully filled Array has an element type known from the fill value.
      if(name==='fill'&&ts.isNewExpression(receiver)&&receiver.expression.getText(sf)==='Array'&&!receiver.typeArguments&&receiver.arguments?.length===1&&n.arguments.length===1&&flagged(receiver)&&safePresent(n.arguments[0])) {
        const fill=n.arguments[0], ft=type(fill);
        const primitive=ft.flags&ts.TypeFlags.NumberLike?'number':ft.flags&ts.TypeFlags.StringLike?'string':ft.flags&ts.TypeFlags.BooleanLike?'boolean':null;
        if(primitive&&nodeEdit(file,sf,receiver,'new Array<'+primitive+'>('+receiver.arguments[0].getText(sf)+')','fully filled typed array',fileFindingsIn(file,sf,n)))return;
      }
      if(name==='setPrototypeOf'&&receiver.getText(sf)==='Object'&&flagged(n)&&n.arguments.length===2&&ts.isExpressionStatement(n.parent)) {
        if(nodeEdit(file,sf,n,'expect(Reflect.setPrototypeOf('+n.arguments.map(v=>v.getText(sf)).join(', ')+')).toBeTrue()','checked test prototype update',fileFindingsIn(file,sf,n)))return;
      }
    }
    ts.forEachChild(n,visit);
  }
  visit(sf);
  // Runtime test registration is intentionally side-effect-only, preserving
  // each conditional require's exact position and module resolution.
  const registrations=[];
  function inspect(n){
    if(ts.isCallExpression(n)&&ts.isIdentifier(n.expression)&&n.expression.text==='require'&&flagged(n)&&ts.isExpressionStatement(n.parent)&&n.arguments.length===1&&ts.isStringLiteral(n.arguments[0])&&/(^|\/)tests$/.test(n.arguments[0].text))registrations.push(n);
    ts.forEachChild(n,inspect);
  }
  if(/\/setup_test\.ts$/.test(file))inspect(sf);
  if(registrations.length){
    const first=registrations[0].parent;
    // A module-level typed side-effect loader is safe regardless of conditional registration.
    const insertion=sf.statements.find(st=>!ts.isImportDeclaration(st)&&!ts.isImportEqualsDeclaration(st));
    if(insertion&&!sf.text.includes('loadRegisteredTests')){
      add(file,insertion.getStart(sf),insertion.getStart(sf),'const loadRegisteredTests: (moduleId: string) => void = require;\n\n','side-effect module loader');
      for(const n of registrations)nodeEdit(file,sf,n.expression,'loadRegisteredTests','side-effect test registration',fileFindingsIn(file,sf,n));
    }
  }
}
const helperFile='tfjs-core/src/test_util.ts';
if(needRejectedError){
  const sf=program.getSourceFile(path.join(root,helperFile));
  const decl=sf.statements.find(n=>ts.isFunctionDeclaration(n)&&n.name?.text==='rejectedErrorMessage');
  if(!decl)throw new Error('Missing existing checked rejection helper');
  const old=decl.getText(sf);
  if(!old.includes('return error.message;'))throw new Error('Unexpected helper body');
  const checked=old.replace('rejectedErrorMessage<T>(promise: Promise<T>): Promise<string>','rejectedError<T>(promise: Promise<T>): Promise<Error>').replace('return error.message;','return error;');
  const wrapper='\n\n/** Returns the message of a runtime-checked Error rejection. */\nexport async function rejectedErrorMessage<T>(promise: Promise<T>): Promise<string> {\n  return (await rejectedError(promise)).message;\n}';
  nodeEdit(helperFile,sf,decl,checked+wrapper,'reuse checked Error rejection boundary',[]);
}
for(const file of imports){
  const sf=program.getSourceFile(path.join(root,file));
  if(sf.text.includes('fixtureChecks'))throw new Error('Import name collision: '+file);
  const first=sf.statements.find(n=>ts.isImportDeclaration(n)||ts.isImportEqualsDeclaration(n));
  if(!first)throw new Error('Missing imports '+file);
  let spec;
  if(file.startsWith('tfjs-core/')){
    let relative=path.posix.relative(path.posix.dirname(file),'tfjs-core/src/test_util');
    if(!relative.startsWith('.'))relative='./'+relative;
    spec='import * as fixtureChecks from '+JSON.stringify(relative)+';\n';
  }else spec="import {test_util as fixtureChecks} from '@tensorflow/tfjs-core';\n";
  add(file,first.getStart(sf),first.getStart(sf),spec,'fixture check import');
}
const manifest={baseline:'331db235a109e0f23ce49db7a42d6998f63bfc77',totalFindings:findings.length,covered:counted.size,categories,files:[]};
for(const [file,edits] of editsByFile){
  const sf=program.getSourceFile(path.join(root,file));
  let next=sf.text;
  const ordered=edits.sort((a,b)=>b.start-a.start||b.end-a.end);
  for(const e of ordered){
    if(next.slice(e.start,e.end)!==e.old)throw new Error('Stale edit '+file);
    next=next.slice(0,e.start)+e.replacement+next.slice(e.end);
  }
  if(next===sf.text)continue;
  // Check existing directive counts and public source boundary before exporting.
  const directives=s=>s.split(/\r?\n/).filter(l=>/^\s*\/\/@cg-(?:ignore|expect-error|expect-warning)\b/.test(l)).map(l=>l.trim()).sort().join('\n');
  if(directives(next)!==directives(sf.text))throw new Error('Directive change '+file);
  writeFileSync(path.join(root,file),next);
  manifest.files.push({path:file,edits:ordered});
}
writeFileSync(manifestPath,JSON.stringify(manifest));
console.log('BULK_SUMMARY '+JSON.stringify({totalFindings:manifest.totalFindings,covered:manifest.covered,categories,files:manifest.files.length}));
for(const f of manifest.files)console.log('BULK_EDIT '+JSON.stringify(f));
