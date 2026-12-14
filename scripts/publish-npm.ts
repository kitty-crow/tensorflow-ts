#!/usr/bin/env node
/**
 * @license
 * Copyright 2020 Google LLC. All Rights Reserved.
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

/*
 * This script publish to npm for all the TensorFlow.js packages. Before you run
 * this script, run `yarn release` and commit the PRs.
 * Then run this script as `yarn publish-npm`.
 */

import {reportCliFailure} from './cli_failure';
import * as argparse from 'argparse';
import chalk from 'chalk';
import * as shell from 'shelljs';
import { RELEASE_UNITS, question, $, getReleaseBranch, checkoutReleaseBranch, ALPHA_RELEASE_UNIT, TFJS_RELEASE_UNIT, selectPackages, getLocalVersion, getNpmVersion, memoize, printReleaseUnit, checkPublishable, runVerdaccio, ReleaseUnit, getVersion, getTagFromVersion, filterPackages, ALL_PACKAGES, WEBSITE_RELEASE_UNIT, getPackages } from './release-util';
import semverCompare from 'semver/functions/compare';
import * as child_process from 'child_process';

import {BAZEL_PACKAGES} from './bazel_packages';
import {requireBoolean, requireRecord, requireString, requireStringArray, requiredEntry} from './release-inputs';

const TMP_DIR = '/tmp/tfjs-publish';
const VERDACCIO_REGISTRY = 'http://127.0.0.1:4873';
const NPM_REGISTRY = 'https://registry.npmjs.org/';

// This script can not publish the tfjs website
const PUBLISHABLE_RELEASE_UNITS = RELEASE_UNITS.filter(r => r !== WEBSITE_RELEASE_UNIT);

async function retry<T>(f: () => T, tries = 3, sleep=5_000): Promise<T> {
  // CG305: Retry preserves the last arbitrary thrown value, including an absent value when no attempts are requested.
  //@cg-expect-error
  let lastError;
  for (let i = 0; i < tries; i++) {
    try {
      return f();
    } catch (e) {
      // CG305: The retry rethrows the original caught value without changing its identity.
      //@cg-expect-error
      lastError = e;
      // CG305: Report the original arbitrary thrown value before retrying.
      //@cg-expect-error
      console.warn(e);
      if (i + 1 < tries) {
        // Only delay if the loop will run again.
        await delay(sleep);
      }
    }
  }
  throw lastError;
}

/**
 * For sets `a` and `b`, compute the set difference `a \ b`
 *
 * The set difference of `a` and `b`, denoted `a \ b`, is the set containing all
 * elements of `a` that are not in `b`
 *
 * @param a The set to subtract from
 * @param b The set to remove from `a` when creating the output set
 */
function setDifference<T>(a: Set<T>, b: Set<T>): Set<T> {
  const difference = new Set<T>();
  for (const val of a) {
    if (!b.has(val)) {
      difference.add(val);
    }
  }
  return difference;
}

const parser = new argparse.ArgumentParser();
parser.addArgument('--git-protocol', {
  action: 'storeTrue',
  help: 'Use the git protocol rather than the http protocol when cloning repos.'
});

parser.addArgument('--registry', {
  type: 'string',
  defaultValue: NPM_REGISTRY,
  help: 'Which registry to install packages from and publish to.',
});

parser.addArgument('--no-otp', {
  action: 'storeTrue',
  help: 'Do not use an OTP when publishing to the registry.',
});

parser.addArgument(['--release-this-branch', '--release-current-branch'], {
  action: 'storeTrue',
  help: 'Release the current branch instead of checking out a new one.',
});

parser.addArgument(['--dry'], {
  action: 'storeTrue',
  help: 'Dry run. Stage all packages in verdaccio but do not publish them to '
      + 'the registry.',
});

parser.addArgument(['--auto-publish-local-newer'], {
  action: 'storeTrue',
  help: 'Automatically publish local packages that have newer versions than'
      + ' the packages in the registry',
});

parser.addArgument(['--ci'], {
  action: 'storeTrue',
  help: 'Enable CI bazel flags for faster compilation and don\'t ask for user '
      + 'input before closing the verdaccio server once tests are done. '
      + 'Has no effect on results.',
});

parser.addArgument(['packages'], {
  type: 'string',
  nargs: '*',
  help: 'Packages to publish. Leave empty to select interactively',
});

function delay(ms: number): Promise<void> {
  return new Promise((resolve) => {
    setTimeout(resolve, ms);
  });
}

// CG305: Publishing without an OTP is supported for registries and configurations that do not require one.
//@cg-expect-error
async function publish(pkg: string, registry: string, otp?: string,
                       build = true) {
  const registryEnv = {
    YARN_REGISTRY: registry,
    NPM_CONFIG_REGISTRY: registry,
    NPM_REGISTRY: registry, // For npx npm-cli-login
  };

  function run(command: string) {
    return $(command, registryEnv);
  }

  function yarn(args: string) {
    return run(`yarn --registry '${registry}' ${args}`);
  }

  async function preparePackage(): Promise<void> {
    console.log(chalk.magenta.bold(`~~~ Preparing package ${pkg}~~~`));
    console.log(chalk.magenta('~~~ Installing packages ~~~'));
    // Without a delay, this sometimes has issues downloading dependencies.
    await delay(5_000);
    // tfjs-node-gpu needs to get some files from tfjs-node.
    if (pkg === 'tfjs-node-gpu') {
      yarn('prep-gpu');
    }
    // Yarn above the other checks to make sure yarn doesn't change the lock
    // file.
    await retry(() => console.log(run(`yarn --registry '${registry}'`)));
    console.log(chalk.magenta('~~~ Build npm ~~~'));
    yarn(pkg === 'tfjs-react-native' ? 'build-npm' : 'build-npm for-publish');
  }

  const startDir = process.cwd();
  try {
    // Use a try block so cwd can be restored in 'finally' if an error occurs.
    shell.cd(pkg);

    checkPublishable('./package.json');

    if (build && !BAZEL_PACKAGES.has(pkg)) {
      await preparePackage();
    }

    // Used for nightly dev releases.
    const version = getVersion('package.json');
    const tag = getTagFromVersion(version);

    let otpFlag = '';
    if (otp) {
      otpFlag = `--otp=${otp} `;
    }

    console.log(
      chalk.magenta.bold(`~~~ Publishing ${pkg} to ${registry} with tag `
        + `${tag} ~~~`));

    let login = '';
    if (registry === VERDACCIO_REGISTRY) {
      // If publishing to verdaccio, we must log in before every command.
      login = 'npx npm-cli-login -u user -p password -e user@example.com && ';
    }

    const bazelPackage = BAZEL_PACKAGES.has(pkg);
    // Node packages upload the addon only when publishing to NPM.
    if (!bazelPackage && registry === NPM_REGISTRY && pkg.startsWith('tfjs-node')) {
      $('yarn build-and-upload-addon publish');
    }
    if (bazelPackage) {
      // Special case for webgpu, which has an additional call to `yarn`.
      const dashes = pkg === 'tfjs-backend-webgpu' ? '-- -- --' : '-- --';
      await retry(() =>
          run(`${login}yarn --registry '${registry}' publish-npm ${dashes} ${otpFlag} --tag=${tag} --force`));
    } else {
      // Publish the package to the registry.
      await retry(() =>
          run(`${login}npm --registry '${registry}' publish --tag=${tag} ${otpFlag}`));
    }
    console.log(`Published ${pkg} to ${registry}.`);

  } finally {
    shell.cd(startDir);
  }
}

function requestedPackagesInOrder(requested: string[]): string[] {
  const allPackages = getPackages(PUBLISHABLE_RELEASE_UNITS);
  const requestedPackages = new Set(requested);
  const packages = allPackages.filter(pkg => requestedPackages.has(pkg));
  const unsupportedPackages = setDifference(requestedPackages, new Set(packages));
  if (unsupportedPackages.size > 0) {
    throw new Error(`Can not publish ${[...unsupportedPackages]}. `
        + `Supported packages are:\n${[...ALL_PACKAGES].join('\n')}`);
  }
  return packages;
}

function validateReleaseUnitIndex(releaseUnitStr: string): number {
  const releaseUnitInt = Number(releaseUnitStr);
  if (releaseUnitInt < 0 || releaseUnitInt >= PUBLISHABLE_RELEASE_UNITS.length) {
    console.log(chalk.red(`Invalid release unit: ${releaseUnitStr}`));
    process.exit(1);
  }
  return releaseUnitInt;
}

async function main() {
  // CG305: Argparse supplies external untyped arguments; requireRecord validates the object before field validation.
  //@cg-expect-error
  const raw = requireRecord(parser.parseArgs(), 'publish arguments');
  const args = {
    // CG305: The untrusted command-line protocol flag is checked by requireBoolean.
    //@cg-expect-error
    git_protocol: requireBoolean(raw.git_protocol, 'git-protocol'),
    // CG305: The untrusted registry argument is checked by requireString.
    //@cg-expect-error
    registry: requireString(raw.registry, 'registry'),
    // CG305: The untrusted OTP option is checked by requireBoolean.
    //@cg-expect-error
    no_otp: requireBoolean(raw.no_otp, 'no-otp'),
    // CG305: The untrusted branch flag is checked by requireBoolean.
    //@cg-expect-error
    release_this_branch: requireBoolean(raw.release_this_branch, 'release-this-branch'),
    // CG305: The untrusted dry-run flag is checked by requireBoolean.
    //@cg-expect-error
    dry: requireBoolean(raw.dry, 'dry'),
    // CG305: The untrusted automatic selection flag is checked by requireBoolean.
    //@cg-expect-error
    auto_publish_local_newer: requireBoolean(raw.auto_publish_local_newer, 'auto-publish-local-newer'),
    // CG305: The untrusted CI flag is checked by requireBoolean.
    //@cg-expect-error
    ci: requireBoolean(raw.ci, 'ci'),
    // CG305: The untrusted package selection is checked by requireStringArray.
    //@cg-expect-error
    packages: requireStringArray(raw.packages, 'packages')
  };

  const killVerdaccio = await runVerdaccio();

  let releaseUnits: ReleaseUnit[];
  if (args.release_this_branch) {
    console.log('Releasing current branch');
    releaseUnits = PUBLISHABLE_RELEASE_UNITS;
  } else {
    PUBLISHABLE_RELEASE_UNITS.forEach(printReleaseUnit);
    console.log();

    const releaseUnitStr =
      await question('Which release unit (leave empty for 0): ');
    const releaseUnitInt = validateReleaseUnitIndex(releaseUnitStr);
    console.log(chalk.blue(`Using release unit ${releaseUnitInt}`));
    console.log();

    const releaseUnit = requiredEntry(PUBLISHABLE_RELEASE_UNITS, releaseUnitInt, 'release unit');
    const {name, } = releaseUnit;

    // Alpha release unit is published with the tfjs release unit.
    const releaseBranch = await getReleaseBranch(
        releaseUnit === ALPHA_RELEASE_UNIT ? TFJS_RELEASE_UNIT.name : name);
    console.log();

    releaseUnits = [releaseUnit];
    checkoutReleaseBranch(releaseBranch, args.git_protocol, TMP_DIR);
    shell.cd(TMP_DIR);
  }

  const getNpmVersionMemoized = memoize((pkg: string) => {
    const version = getLocalVersion(pkg);
    const tag = getTagFromVersion(version);
    return getNpmVersion(pkg, args.registry, tag);
  });

  async function getVersions(pkg: string) {
    const localVersion = getLocalVersion(pkg);
    const npmVersion = await getNpmVersionMemoized(pkg);
    let localIsNewer = true;
    if (npmVersion !== '') {
      // Unpublished tags return '' for their version.
      localIsNewer = semverCompare(localVersion, npmVersion) > 0;
    }
    return {localVersion, npmVersion, localIsNewer};
  }

  async function packageSelected(pkg: string) {
      // Automatically select local packages with version numbers greater than
      // npm.
      try {
        const {localVersion, localIsNewer} = await getVersions(pkg);
        return localVersion !== '0.0.0' && localIsNewer;
      } catch (e) {
        // CG305: Package selection logs arbitrary lookup failures before returning false.
        //@cg-expect-error
        console.warn(e);
        return false;
      }
  }

  // Get the list of packages to build and publish.
  // There are three ways packages can be selected.
  // 1. By passing them as CLI arguments in `packages`.
  // 2. Automatically based on the versions on npm.
  // 3. Interactively on the command line.
  let packages: string[];
  if (args.packages.length > 0) {
    // Get packages to publish from the 'packages' arg
    // Filter from the set of all packages to make sure they end up
    // in topological order.
    packages = requestedPackagesInOrder(args.packages);
  } else {
    packages = await selectUnspecifiedPackages();
  }

  async function formatPackageVersion(pkg: string): Promise<string> {
    // Add the local and remote versions to the printed name.
    try {
      const {localVersion, npmVersion, localIsNewer} = await getVersions(pkg);
      const pkgWithVersion =
        `${pkg.padEnd(20)} (${npmVersion ?? 'unpublished'} → ${localVersion})`;
      if (localIsNewer) {
        return chalk.bold(pkgWithVersion);
      } else {
        return pkgWithVersion;
      }
    } catch (e) {
      // CG305: Version display logs arbitrary lookup failures before returning the original package name.
      //@cg-expect-error
      console.warn(e);
      return pkg;
    }
  }

  async function selectUnspecifiedPackages(): Promise<string[]> {
    if (args.auto_publish_local_newer) {
    // Automatically select packages based on npm versions
      const selected = await filterPackages(packageSelected, PUBLISHABLE_RELEASE_UNITS);
      console.log(`Publishing ${selected}`);
      return selected;
    }
    // Select packages interactively
    return selectPackages({
      message: 'Select packages to publish',
      releaseUnits,
      selected: packageSelected,
      modifyName: formatPackageVersion
    });
  }

  // Yarn in the top-level to download Bazel
  $('yarn');
  console.log();

  // Pre-build all the bazel packages in a single bazel command for better
  // efficiency.
  const bazelTargets = packages.filter(pkg => BAZEL_PACKAGES.has(pkg))
    .map(name => `//${name}:${name}_pkg`);

  const bazelArgs = ['bazel', 'build']
  if (args.ci) {
    // Disabled for now since github actions don't have a gcp key currently.
    // bazelArgs.push('--config=ci');
  }
  // Use child_process.spawnSync to show bazel build progress.
  const result = child_process.spawnSync('yarn',
                                         [...bazelArgs, ...bazelTargets],
                                         {stdio:'inherit'});
  if (result.status !== 0) {
    throw new Error(`Bazel process failed with exit code ${result.status}`);
  }

  // Build and publish all packages to a local Verdaccio repo for staging.
  console.log(
    chalk.magenta.bold('~~~ Staging packages locally in Verdaccio ~~~'));

  try {
    for (const pkg of packages) {
      await publish(pkg, VERDACCIO_REGISTRY);
    }
  } catch (e) {
    // Make sure to kill the verdaccio server before exiting even if publish
    // throws an error. Otherwise, it blocks the port for the next run.
    killVerdaccio();
    // CG305: Registry cleanup must rethrow the original publishing failure.
    //@cg-expect-error
    throw e;
  }

  if (args.dry) {
    console.log('Not publishing packages due to \'--dry\'');
  }
  if (args.dry && !args.ci) {
    await question('Press enter to quit verdaccio.');
  }
  if (args.dry) {
    killVerdaccio();
    process.exit(0);
    return;
  }
  // Publish all built packages to the selected registry
  let otp = '';
  if (!args.no_otp) {
    otp = await question(`Enter one-time password from your authenticator: `);
  }
  console.log(`Publishing packages to ${args.registry}`);

  killVerdaccio();

  const toPublish = [...packages];
  while (toPublish.length > 0) {
    // Using a while loop instead of .map since a stale OTP will require
    // a retry.
    const pkg = requiredEntry(toPublish, 0, 'package to publish');
    if (args.no_otp) {
      await publish(pkg, args.registry, '', false);
      toPublish.shift(); // Remove the published package from 'toPublish'.
      continue;
    }

    try {
      await publish(pkg, args.registry, otp, false)
      toPublish.shift(); // Remove the published package from 'toPublish'.
    } catch (err) {
      // CG305: A rejected publish can carry any value; retry only a checked OTP error.
      //@cg-expect-error
      if (err instanceof Error && err.message.includes('code EOTP')) {
        // Try again with a new otp
        otp = await question(`OTP ${otp} failed. Enter a new one-time `
                             + `password from your authenticator: `);
        continue; // Don't shift the package since it failed to publish.
      }
      // CG305: Non-OTP publishing failures must propagate without replacing the thrown value.
      //@cg-expect-error
      throw err;
    }
  }

  console.log(`Published packages to ${args.registry}`);

  process.exit(0);
}

main().catch(reportCliFailure);
