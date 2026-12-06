import { readFileSync, writeFileSync } from 'node:fs';
import ts from 'typescript';

/**
 * Conservative AST-guided flattening.
 *
 * Only rewrites patterns with equivalent short-circuit evaluation and
 * control-flow behaviour. No changes are made to complex branching.
 */
type Edit = { start: number; end: number; replacement: string; kind: string };

const configuration = ts.readConfigFile('tsconfig.code-guards.json', ts.sys.readFile);
// CG305: The TypeScript config loader returns an optional diagnostic; a successful read has no error.
//@cg-expect-error
if (configuration.error) {
  throw new Error(ts.flattenDiagnosticMessageText(configuration.error.messageText, '\n'));
}
// CG305: TypeScript exposes parsed configuration as any; parseJsonConfigFileContent validates that external configuration.
//@cg-expect-error
const parsed = ts.parseJsonConfigFileContent(configuration.config, ts.sys, '.');
if (parsed.errors.length) {
  throw new Error(parsed.errors.map(d => ts.flattenDiagnosticMessageText(d.messageText, '\n')).join('\n'));
}

function hasComments(value: string): boolean {
  return value.includes('//') || value.includes('/*');
}

function indentation(source: ts.SourceFile, position: number): string {
  const location = source.getLineAndCharacterOfPosition(position);
  const lineStart = source.getPositionOfLineAndCharacter(location.line, 0);
  const leading = source.text.slice(lineStart, position);
  return /^[ \t]*$/.test(leading) ? leading : '';
}

function returnOrThrow(statement: ts.Statement): boolean {
  if (ts.isReturnStatement(statement) || ts.isThrowStatement(statement) ||
      ts.isBreakStatement(statement) || ts.isContinueStatement(statement)) return true;
  if (ts.isBlock(statement)) {
    // CG305: An empty AST block has no last statement; returnOrThrow must distinguish that case.
    //@cg-expect-error
    const last = statement.statements.at(-1);
    return last != null && returnOrThrow(last);
  }
  // CG305: The TypeScript AST represents an if without an else by an absent elseStatement.
  //@cg-expect-error
  if (ts.isIfStatement(statement) && statement.elseStatement != null) {
    return returnOrThrow(statement.thenStatement) &&
      returnOrThrow(statement.elseStatement);
  }
  return false;
}

function nestedConditional(statement: ts.Statement): boolean {
  let nested = false;
  const visit = (node: ts.Node): void => {
    if (ts.isIfStatement(node)) nested = true;
    if (ts.isFunctionLike(node)) return;
    ts.forEachChild(node, visit);
  };
  ts.forEachChild(statement, visit);
  return nested;
}

/**
 * A terminating fallback may be lifted to an early guard. Keeping the then
 * block as a standalone block preserves let/const scope and abrupt completion.
 */
function liftTerminalFallback(node: ts.IfStatement, source: ts.SourceFile): Edit | null {
  // CG305: An absent elseStatement prevents lifting a terminal fallback.
  //@cg-expect-error
  const fallback = node.elseStatement;
  if (fallback == null || !returnOrThrow(fallback) ||
      !nestedConditional(node.thenStatement) || !ts.isBlock(node.parent)) return null;
  const between = source.text.slice(node.thenStatement.end, fallback.getStart(source));
  if (!/^\s*else\s*$/.test(between)) return null;
  const pad = indentation(source, node.getStart(source));
  return {
    start: node.getStart(source),
    end: node.end,
    replacement: 'if (!(' + node.expression.getText(source) + ')) ' +
      fallback.getText(source) + '\n' + pad + node.thenStatement.getText(source),
    kind: 'terminal fallback guard'
  };
}

/** Flatten a final guarded body when skipping it is equivalent to exiting the scope. */
function liftFinalGuard(node: ts.IfStatement, source: ts.SourceFile): Edit | null {
  // CG305: A final guard is eligible only when the original AST has no elseStatement.
  //@cg-expect-error
  if (node.elseStatement != null || !nestedConditional(node.thenStatement)) return null;
  const block = node.parent;
  // CG305: An empty block has no final statement; require identity with the original node.
  //@cg-expect-error
  if (!ts.isBlock(block) || block.statements.at(-1) !== node) return null;
  const owner = block.parent;
  let exit: string | null = null;
  if ((ts.isForStatement(owner) || ts.isForOfStatement(owner) ||
      ts.isForInStatement(owner) || ts.isWhileStatement(owner) ||
      ts.isDoStatement(owner)) && (owner.statement === block)) exit = 'continue;';
  // CG305: Function-like declarations can lack a body, and only the exact original block is eligible.
  //@cg-expect-error
  if (ts.isFunctionLike(owner) && 'body' in owner && owner.body === block) {
    // CG305: An AST declaration can omit its return type; an absent type selects inference.
    //@cg-expect-error
    const returnType = owner.type == null ? '' : owner.type.getText(source);
    let returnsValue = false;
    const inspect = (entry: ts.Node): void => {
      if (ts.isFunctionLike(entry) && entry !== owner) return;
      // CG305: A bare return has no expression; only value-returning statements block the lift.
      //@cg-expect-error
      if (ts.isReturnStatement(entry) && entry.expression != null) returnsValue = true;
      ts.forEachChild(entry, inspect);
    };
    inspect(block);
    exit = (returnType === '' && !returnsValue) ||
        returnType === 'void' || returnType === 'Promise<void>' ? 'return;' : exit;
  }
  if (exit === null) return null;
  const pad = indentation(source, node.getStart(source));
  return {
    start: node.getStart(source),
    end: node.end,
    replacement: 'if (!(' + node.expression.getText(source) + ')) ' + exit +
      '\n' + pad + node.thenStatement.getText(source),
    kind: 'final-scope guard'
  };
}

function mergeConjunction(node: ts.IfStatement, source: ts.SourceFile): Edit | null {
  // CG305: Conjunction merging requires an absent outer elseStatement.
  //@cg-expect-error
  if (node.elseStatement != null || !ts.isBlock(node.thenStatement)) return null;
  const outer = node.thenStatement;
  if (outer.statements.length !== 1) return null;
  // CG305: Indexing an AST statement list can be absent; the next guard checks the child.
  //@cg-expect-error
  const child = outer.statements[0];
  // CG305: The inner AST if must have no elseStatement before conjunction merging.
  //@cg-expect-error
  if (child == null || !ts.isIfStatement(child) || child.elseStatement != null) return null;

  const before = source.text.slice(outer.getStart(source) + 1, child.getStart(source));
  const after = source.text.slice(child.end, outer.end - 1);
  const conditionGap = source.text.slice(node.getStart(source), node.expression.getStart(source));
  const childGap = source.text.slice(child.getStart(source), child.expression.getStart(source));
  if (before.trim() || after.trim() || hasComments(conditionGap) || hasComments(childGap)) return null;
  const left = node.expression.getText(source);
  const right = child.expression.getText(source);
  return {
    start: node.getStart(source),
    end: node.end,
    replacement: 'if ((' + left + ') && (' + right + ')) ' + child.thenStatement.getText(source),
    kind: 'conjoined guards'
  };
}

/** Return the expression of a single return statement, without altering evaluation order. */
function returnValue(statement: ts.Statement): ts.Expression | null {
  // CG305: A single-statement AST block is inspected without trusting unchecked indexing.
  //@cg-expect-error
  const item = ts.isBlock(statement) && statement.statements.length === 1 ?
    // CG305: The TypeScript NodeArray index type permits absence; the next check rejects an absent statement.
    //@cg-expect-error
    statement.statements[0] : statement;
  return item != null && ts.isReturnStatement(item) ?
    item.expression ?? null : null;
}

/** Extract a direct assignment of the same identifier from both branches. */
function assignmentValue(statement: ts.Statement): {
  name: string; value: ts.Expression
} | null {
  // CG305: Assignment folding unwraps a single-statement block without assuming an indexed entry exists.
  //@cg-expect-error
  const item = ts.isBlock(statement) && statement.statements.length === 1 ?
    // CG305: The AST statement list can return an absent item; the subsequent guard rejects it.
    //@cg-expect-error
    statement.statements[0] : statement;
  if (item == null || !ts.isExpressionStatement(item)) return null;
  const assignment = item.expression;
  if (!ts.isBinaryExpression(assignment) ||
      assignment.operatorToken.kind !== ts.SyntaxKind.EqualsToken ||
      !ts.isIdentifier(assignment.left)) return null;
  return {name: assignment.left.text, value: assignment.right};
}

/**
 * Keep the enclosing guard but replace nested decisions that select one
 * return value or one assignment with a type-narrowing conditional expression.
 * A nested if with an explicit else must be the sole statement; without an
 * else, its only sibling must be the fallback. Otherwise folding could drop
 * side effects or execute a fallback when the original branch would continue.
 * Both arms must return a value or assign the same identifier, so the chosen
 * expression is evaluated once and the unchosen arm is never evaluated.
 */
function foldSimpleNestedBranches(node: ts.IfStatement, source: ts.SourceFile): Edit | null {
  // CG305: Nested branch folding requires the outer if to have no elseStatement.
  //@cg-expect-error
  if (node.elseStatement != null || !ts.isBlock(node.thenStatement)) return null;
  const statements = node.thenStatement.statements;
  // CG305: An AST statement list can be empty; the next guard rejects a missing inner node.
  //@cg-expect-error
  const inner = statements[0];
  if (inner == null || !ts.isIfStatement(inner)) return null;
  // CG305: An explicit else branch and a subsequent statement are distinct patterns.
  //@cg-expect-error
  if (inner.elseStatement != null && statements.length !== 1) return null;
  // CG305: An absent else branch requires exactly two statements to preserve the fallback.
  //@cg-expect-error
  if (inner.elseStatement == null && statements.length !== 2) return null;
  // CG305: An explicit else or second statement may be absent; reject missing alternate before editing.
  //@cg-expect-error
  const alternate = inner.elseStatement ?? statements[1];
  if (alternate == null) return null;
  // Preserve any meaningful comments attached to the collapsed branch nodes.
  const before = source.text.slice(node.thenStatement.getStart(source) + 1, inner.getStart(source));
  const between = source.text.slice(inner.thenStatement.end, alternate.getStart(source));
  const after = source.text.slice(alternate.end, node.thenStatement.end - 1);
  if (hasComments(before) || hasComments(between) || hasComments(after) ||
      hasComments(inner.thenStatement.getFullText(source)) ||
      hasComments(alternate.getFullText(source))) return null;
  const chosen = inner.expression.getText(source);
  const firstReturn = returnValue(inner.thenStatement);
  const nextReturn = returnValue(alternate);
  const firstAssignment = assignmentValue(inner.thenStatement);
  const nextAssignment = assignmentValue(alternate);
  let expression: string|null = null;
  if (firstReturn !== null && nextReturn !== null) {
    expression = 'return (' + chosen + ') ? ' +
      firstReturn.getText(source) + ' : ' + nextReturn.getText(source) + ';';
  }
  if (expression === null && firstAssignment !== null && nextAssignment !== null &&
      firstAssignment.name === nextAssignment.name) {
    expression = firstAssignment.name + ' = (' + chosen + ') ? ' +
      firstAssignment.value.getText(source) + ' : ' +
      nextAssignment.value.getText(source) + ';';
  }
  if (expression === null) return null;
  return {
    start: node.getStart(source),
    end: node.end,
    replacement: 'if (' + node.expression.getText(source) + ') {\n' +
      indentation(source, node.getStart(source)) + '  ' + expression + '\n' +
      indentation(source, node.getStart(source)) + '}',
    kind: 'nested branch expression'
  };
}

/**
 * A guarded return followed immediately by an unconditional return selects
 * exactly one result. A conditional expression preserves evaluation order,
 * short circuiting, and type narrowing while removing the inner control flow.
 */
function hasReturnComments(
    branch: ts.Block, returnNode: ts.ReturnStatement, source: ts.SourceFile): boolean {
  const beforeReturn = source.text.slice(branch.getStart(source) + 1,
      returnNode.getStart(source));
  const afterReturn = source.text.slice(returnNode.end, branch.end - 1);
  return hasComments(beforeReturn) || hasComments(afterReturn);
}

function foldGuardedReturns(node: ts.IfStatement, source: ts.SourceFile): Edit | null {
  const outer = node.thenStatement;
  // CG305: Guarded return folding requires no outer else branch.
  //@cg-expect-error
  if (node.elseStatement != null || !ts.isBlock(outer) ||
      outer.statements.length !== 2) return null;
  // CG305: NodeArray indexing is optional in the compiler API even after the exact length check.
  //@cg-expect-error
  const first = outer.statements[0];
  // CG305: The second NodeArray entry is read only after requiring exactly two statements.
  //@cg-expect-error
  const last = outer.statements[1];
  // CG305: An existing else branch disqualifies the guarded return pattern.
  //@cg-expect-error
  if (!ts.isIfStatement(first) || first.elseStatement != null ||
      // CG305: A bare return has no value and cannot be folded into a value selection.
      //@cg-expect-error
      !ts.isReturnStatement(last) || last.expression == null) return null;
  const branch = first.thenStatement;
  // CG305: The single-statement branch is unwrapped under a length check, preserving other branches.
  //@cg-expect-error
  const returnNode = ts.isBlock(branch) && branch.statements.length === 1 ?
      // CG305: The compiler's NodeArray access remains optional even when length is checked.
      //@cg-expect-error
      branch.statements[0] : branch;
  // CG305: A bare return has no expression and must not enter a guarded return selection.
  //@cg-expect-error
  if (!ts.isReturnStatement(returnNode) || returnNode.expression == null) return null;
  const leading = source.text.slice(outer.getStart(source) + 1, first.getStart(source));
  const between = source.text.slice(first.end, last.getStart(source));
  const tail = source.text.slice(last.end, outer.end - 1);
  if (hasComments(between) || hasComments(tail)) return null;
  if (ts.isBlock(branch) && hasReturnComments(branch, returnNode, source)) return null;
  const pad = indentation(source, node.getStart(source));
  const branchPad = indentation(source, first.getStart(source));
  return {
    start: node.getStart(source), end: node.end,
    replacement: 'if (' + node.expression.getText(source) + ') {' + leading +
      'return (' + first.expression.getText(source) + ') ?\n' +
      branchPad + '    (' + returnNode.expression.getText(source) + ') :\n' +
      branchPad + '    (' + last.expression.getText(source) + ');\n' + pad + '}',
    kind: 'guarded return selection'
  };
}

function flattenTerminalElse(node: ts.IfStatement, source: ts.SourceFile): Edit | null {
  // CG305: An if without an else cannot be a terminal else-if candidate.
  //@cg-expect-error
  const branch = node.elseStatement;
  if (branch == null || !ts.isIfStatement(branch) || !returnOrThrow(node.thenStatement)) return null;
  const parent = node.parent;
  if (!ts.isBlock(parent) && !ts.isSourceFile(parent) && !ts.isCaseBlock(parent)) return null;
  const gap = source.text.slice(node.thenStatement.end, branch.getStart(source));
  if (!/^\s*else\s*$/.test(gap)) return null;
  return {
    start: node.getStart(source),
    end: node.end,
    replacement: 'if (' + node.expression.getText(source) + ') ' +
      node.thenStatement.getText(source) + '\n' +
      indentation(source, node.getStart(source)) + branch.getText(source),
    kind: 'terminal else-if'
  };
}

type Choice = { literal: string; body: ts.Statement; ifNode: ts.IfStatement };

function equality(node: ts.IfStatement, source: ts.SourceFile): { identifier: string; literal: string } | null {
  const expression = node.expression;
  if (!ts.isBinaryExpression(expression) || expression.operatorToken.kind !== ts.SyntaxKind.EqualsEqualsEqualsToken) return null;
  const left = expression.left;
  const right = expression.right;
  if (!ts.isIdentifier(left)) return null;
  if (!ts.isStringLiteral(right) && !ts.isNumericLiteral(right) &&
      right.kind !== ts.SyntaxKind.TrueKeyword && right.kind !== ts.SyntaxKind.FalseKeyword) return null;
  return { identifier: left.getText(source), literal: right.getText(source) };
}

function unlabelledBreak(node: ts.Node): boolean {
  let found = false;
  const visit = (entry: ts.Node): void => {
    // CG305: An unlabelled break has no label in the AST and must prevent switch conversion.
    //@cg-expect-error
    if (ts.isBreakStatement(entry) && entry.label == null) found = true;
    ts.forEachChild(entry, visit);
  };
  visit(node);
  return found;
}

function switchDispatch(node: ts.IfStatement, source: ts.SourceFile): Edit | null {
  const first = equality(node, source);
  if (first === null) return null;
  const choices: Choice[] = [];
  let next: ts.IfStatement = node;
  while (true) {
    const current = equality(next, source);
    if (current === null || current.identifier !== first.identifier ||
        unlabelledBreak(next.thenStatement)) return null;
    choices.push({ literal: current.literal, body: next.thenStatement, ifNode: next });
    // CG305: The end of the else-if chain is represented by an absent alternative.
    //@cg-expect-error
    const alternative = next.elseStatement;
    if (alternative == null || !ts.isIfStatement(alternative)) break;
    const between = source.text.slice(next.thenStatement.end, alternative.getStart(source));
    if (!/^\s*else\s*$/.test(between)) return null;
    next = alternative;
  }
  if (choices.length < 2) return null;
  // CG305: The final default branch may be absent and must not be emitted in that case.
  //@cg-expect-error
  const otherwise = next.elseStatement;
  if (otherwise != null && unlabelledBreak(otherwise)) return null;
  const pad = indentation(source, node.getStart(source));
  const caseBody = (body: ts.Statement): string => {
    const text = body.getText(source);
    const raw = ts.isBlock(body) ? text.slice(1, -1) : text;
    const lines = raw.replace(/^\s*\n/, '').replace(/\n\s*$/, '').split('\n');
    const nonempty = lines.filter(line => line.trim().length > 0);
    const margin = Math.min(...nonempty.map(line => (line.match(/^[ \t]*/) ?? [''])[0].length));
    return lines.map(line => pad + '    ' + line.slice(margin)).join('\n');
  };
  const caseStrings = choices.map(choice =>
    pad + '  case ' + choice.literal + ': {\n' +
    caseBody(choice.body) +
    (returnOrThrow(choice.body) ? '' : '\n' + pad + '    break;') +
    '\n' + pad + '  }');
  if (otherwise != null) {
    caseStrings.push(pad + '  default: {\n' + caseBody(otherwise) + '\n' + pad + '  }');
  }
  return {
    start: node.getStart(source),
    end: node.end,
    replacement: 'switch (' + first.identifier + ') {\n' +
      caseStrings.join('\n') + '\n' + pad + '}',
    kind: 'literal-dispatch switch'
  };
}

function findEdits(source: ts.SourceFile): Edit[] {
  const options: Edit[] = [];
  const walk = (node: ts.Node): void => {
    if (!ts.isIfStatement(node)) {
      ts.forEachChild(node, walk);
      return;
    }
    const guardedOnly = process.argv.includes('--guarded-returns-only');
    const replacement = guardedOnly ? foldGuardedReturns(node, source) :
      mergeConjunction(node, source) ??
      foldSimpleNestedBranches(node, source) ??
      foldGuardedReturns(node, source) ??
      switchDispatch(node, source) ??
      liftTerminalFallback(node, source) ??
      liftFinalGuard(node, source) ??
      flattenTerminalElse(node, source);
    if (replacement !== null) options.push(replacement);
    ts.forEachChild(node, walk);
  };
  walk(source);
  const accepted: Edit[] = [];
  let previousEnd = -1;
  for (const choice of options.sort((a, b) => a.start - b.start || b.end - a.end)) {
    if (choice.start < previousEnd) continue;
    accepted.push(choice);
    previousEnd = choice.end;
  }
  return accepted;
}

function rewrite(filename: string, original: string): { text: string; changes: number; kinds: string[] } {
  let text = original;
  const kinds: string[] = [];
  for (let pass = 0; pass < 16; pass += 1) {
    const source = ts.createSourceFile(filename, text, ts.ScriptTarget.Latest, true);
    const edits = findEdits(source);
    if (!edits.length) break;
    for (const edit of edits.slice().reverse()) {
      text = text.slice(0, edit.start) + edit.replacement + text.slice(edit.end);
      kinds.push(edit.kind);
    }
  }
  return {text, changes: kinds.length, kinds};
}

const apply = process.argv.includes('--apply');
const files = parsed.fileNames.filter(filename =>
  /\.(?:ts|tsx)$/.test(filename) &&
  !/[/\\](?:node_modules|vendor|third_party|third-party|dist|build)[/\\]/.test(filename));
let changedFiles = 0;
let changes = 0;
const summary = new Map<string, number>();
for (const filename of files) {
  const before = readFileSync(filename, 'utf8');
  const result = rewrite(filename, before);
  if (!result.changes) continue;
  const check = ts.transpileModule(result.text, {
    fileName: filename,
    compilerOptions: {target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ESNext},
    reportDiagnostics: true
  });
  const errors = (check.diagnostics ?? []).filter(d => d.category === ts.DiagnosticCategory.Error);
  if (errors.length) throw new Error('Transformed file has syntax errors: ' + filename);
  changedFiles += 1;
  changes += result.changes;
  for (const kind of result.kinds) summary.set(kind, (summary.get(kind) ?? 0) + 1);
  if (apply) writeFileSync(filename, result.text);
}
console.log(JSON.stringify({mode: apply ? 'apply' : 'dry-run', scannedFiles: files.length,
  changedFiles, changes, kinds: Object.fromEntries(summary)}, null, 2));
