/**
 * @license
 * Copyright 2022 Google LLC. All Rights Reserved.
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

import * as argparse from 'argparse';
import {spawnSync, exec} from 'child_process';
import * as fs from 'fs';
import * as path from 'path';
import * as rimraf from 'rimraf';
import {BAZEL_PACKAGES} from '../scripts/bazel_packages';

const parser = new argparse.ArgumentParser();

parser.addArgument('tfjs_package', {
  type: String,
  help: 'tfjs package to build dependencies for',
  nargs: '*',
});

parser.addArgument('--all', {
  action: 'store_true',
  help: 'Build all packages',
});

parser.addArgument('--bazel_options', {
  type: String,
  default: '',
  help: 'Options to pass to Bazel',
});

/**
 * Build bazel dependencies for the packages specified by the repeated argument
 * tfjs_package. If the package is a Bazel package, also build the package
 * itself.
 *
 * @example 'yarn build-deps-for tfjs-react-native' builds all bazel
 * dependencies for @tensorflow/tfjs-react-native.
 *
 * @example 'yarn build-deps-for tfjs-backend-cpu' builds all bazel
 * dependencies for @tensorflow/tfjs-backend-cpu and builds tfjs-backend-cpu
 * (since it's a Bazel package).
 *
 * @example 'yarn build-deps-for --all' builds all bazel packages.
 */
async function buildTargets(targets: string[], bazelOptions: string) {
  if (process.platform === 'win32') {
    const child = exec('yarn bazel build --color=yes '
      + `${bazelOptions} ${targets.join(' ')}`);
    await new Promise<number|null>((resolve, reject) => {
      child.stdout.pipe(process.stdout);
      child.stderr.pipe(process.stderr);
      child.on('exit', code => {
        if (code !== 0) {
          reject(code);
        }
        resolve(code);
      });
    });
    return;
  }
  // Use spawnSync instead of exec for prettier printing.
  const bazelArgs = ['bazel', 'build'];
  if (bazelOptions) {
    bazelArgs.push(bazelOptions);
  }
  bazelArgs.push(...targets);
  spawnSync('yarn', bazelArgs, {stdio:'inherit'});
}

async function main() {
  // CG305: ArgumentParser has no typed parse result; the configured options define the local namespace.
  //@cg-expect-error
  const args: {tfjs_package: string[], all: boolean, bazel_options: string} = parser.parseArgs();
  const packageNames: string[] = args.tfjs_package;

  let targets: string[];
  if (args.all) {
    targets = [...BAZEL_PACKAGES].map(dirToTarget);
  } else {
    const bazelDeps = findTransitiveBazelDeps(packageNames);
    targets = [...bazelDeps].map(dirToTarget);
  }

  if (targets.length > 0) {
    await buildTargets(targets, args.bazel_options);
  }

  const tfjsDir = `${__dirname}/node_modules/@tensorflow`;
  rimraf.sync(tfjsDir);
  fs.mkdirSync(tfjsDir, {recursive: true});

  // Copy all built packages to node_modules. Note that this does not install
  // their dependencies, but that's okay since the node resolution algorithm
  // will find dependencies in the root node_modules folder of the repository.
  for (const pkg of BAZEL_PACKAGES) {
    const pkgPath = path.normalize(
      `${__dirname}/../dist/bin/${pkg}/${pkg}_pkg`);

    if (fs.existsSync(pkgPath)) {
      const newPath = path.join(tfjsDir, pkg);
      copyRecursive(pkgPath, newPath);
    }
  }
  chmodRecursive(tfjsDir);
}

/**
 * Get all dependencies and devDependencies of a tfjs package.
 *
 * @param packageName The package name (without @tensorflow/).
 */
function getDeps(packageName: string): Set<string> {
  const packageJsonPath = path.normalize(
    `${__dirname}/../${packageName}/package.json`);

  const pkg = fs.readFileSync(packageJsonPath).toString('utf8');
  const parsedPkg = JSON.parse(pkg) as {
    // CG305: A package manifest may omit its dependencies object.
    //@cg-expect-error
    dependencies?: Record<string, string>,
    // CG305: A package manifest may omit its devDependencies object.
    //@cg-expect-error
    devDependencies?: Record<string, string>,
  };

  const allDeps = new Set<string>();
  function addDepsFrom(record: Record<string, string>) {
    for (const key of Object.keys(record)) {
      allDeps.add(key);
    }
  }
  addDepsFrom(parsedPkg.dependencies ?? {});
  addDepsFrom(parsedPkg.devDependencies ?? {});
  return allDeps;
}

/**
 * Get just the @tensorflow/ scoped deps of a tfjs package.
 *
 * @param packageName The package name (without @tensorflow/).
 * @returns The tfjs package names (not paths) of immediate dependencies.
 */
function getTfjsDeps(packageName: string): Set<string> {
  const deps = getDeps(packageName);
  const tfjsDeps = new Set<string>();
  for (const dep of deps) {
    const match = dep.match(/@tensorflow\/(.*)/);
    if (match === null) {
      continue;
    }
    // The single capture is mandatory on every successful match, even when empty.
    tfjsDeps.add(match[1] ?? '');
  }
  return tfjsDeps;
}

/**
 * Find the set of tfjs Bazel packages that the given packages depend on,
 * including transitively.
 *
 * @param packages An array of tfjs package names to check for Bazel
 * dependencies
 * @returns The set of TFJS packages that constitute the edge between the Bazel
 * build graph and the npm build graph, i.e. the minimum set of Bazel packages
 * that need to be built in order to build the packages listed in `packages`.
 */
function findTransitiveBazelDeps(packages: readonly string[]): Set<string> {
  let toVisit = new Set([...packages]);
  const visited = new Set<string>();
  const bazelPackages = new Set<string>();

  while (toVisit.size > 0) {
    for (const pkg of toVisit) {
      if (BAZEL_PACKAGES.has(pkg)) {
        bazelPackages.add(pkg);
      } else {
        const deps = getTfjsDeps(pkg);
        // Only add deps that haven't been visited
        const newDeps = [...deps].filter(dep => !visited.has(dep));
        toVisit = new Set([...toVisit, ...newDeps]);
      }
      visited.add(pkg);
      toVisit.delete(pkg);
    }
  }

  return bazelPackages;
}

/**
 * Get the bazel target from a tfjs package's directory.
 *
 * @param dir The tfjs package's directory.
 * @returns The bazel target to build the tfjs package.
 */
function dirToTarget(dir: string) {
  return `//${dir}:${dir}_pkg`;
}

/**
 * Recursively copy a file or directory.
 *
 * @param src The source directory.
 * @param dest The destination to copy src to.
 */
function copyRecursive(src: string, dest: string) {
  // Avoid 'cp -r', which Windows does not suppport
  const stat = fs.lstatSync(src);
  if (stat.isFile()) {
    fs.copyFileSync(src, dest);
    return;
  }
  if (stat.isDirectory()) {
    const contents = fs.readdirSync(src);
    fs.mkdirSync(dest);
    for (let name of contents) {
      copyRecursive(path.join(src, name),
                    path.join(dest, name));
    }
  }
}

/**
 * Map a function on all files and directories under a path.
 *
 * @param rootPath The path where the function will be mapped.
 * @param mapFn The function to map on all subpaths of the rootPath.
 */
function mapFiles(rootPath: string, mapFn: (path: string) => void) {
  mapFn(rootPath);
  const stat = fs.lstatSync(rootPath);
  if (stat.isDirectory()) {
    const contents = fs.readdirSync(rootPath);
    for (let subPath of contents) {
      mapFiles(path.join(rootPath, subPath), mapFn);
    }
  }
}

/**
 * Recursively change permissions of files to 775.
 *
 * @param rootPath The path where permissions are changed.
 */
function chmodRecursive(rootPath: string) {
  mapFiles(rootPath, path => fs.chmodSync(path, 0o775));
}

// CG305: A rejected Promise may carry an arbitrary reason; the script logs it unchanged.
//@cg-expect-error
main().catch((error: unknown) => {
  console.error(error);
  process.exitCode = 1;
});
