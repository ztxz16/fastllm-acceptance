import { spawnSync } from 'node:child_process'
import { appendFileSync, copyFileSync, cpSync, mkdirSync, mkdtempSync, rmSync } from 'node:fs'
import { resolve, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { createRequire } from 'node:module'
import { hubRoot, runtime } from './checkout.mjs'

const here = fileURLToPath(new URL('.', import.meta.url))
const groups = {
  ui: ['agent-threads', 'bench', 'contracts', 'metrics', 'polling', 'share', 'native-v1', 'engine-images'],
  gateway: ['gateway'],
  updates: ['updates'],
  server: ['server'],
  media: ['media'],
}
const [name = 'ui', ...args] = process.argv.slice(2)
function run(program, args, opts = {}) {
  const child = spawnSync(program, args, { cwd: hubRoot, stdio: 'inherit', windowsHide: true, ...opts })
  if (child.error) throw child.error
  process.exitCode = child.status ?? 1
}
if (name === 'rust') {
  // Cargo discovers integration tests inside a package. Copy only sources to a
  // private workspace so neither checkout needs generated files or path dependencies.
  const local = resolve(here, '../.local')
  mkdirSync(local, { recursive: true })
  const dir = mkdtempSync(join(local, 'hub-'))
  try {
    for (const path of [
      'Cargo.lock',
      'Cargo.toml',
      'src',
      'vendor/fastllm-bench/builtin.rs',
      'vendor/fastplugin',
      'examples',
      'spec',
      'desktop/Cargo.toml',
      'desktop/src',
      'protocol/Cargo.toml',
      'protocol/src',
      'gateway/Cargo.toml',
      'gateway/src',
    ]) {
      cpSync(join(hubRoot, path), join(dir, path), {
        recursive: true,
        dereference: false,
        filter: (p) => !/[\\/](target|\.git|\.local|node_modules)$/.test(p),
      })
    }
    mkdirSync(join(dir, 'tests'))
    // Exercise the private transfer boundary only in the disposable test checkout.
    const studio = join(dir, 'src', 'studio')
    copyFileSync(join(here, 'setup.rs'), join(studio, 'setup_test.rs'))
    appendFileSync(join(studio, 'setup.rs'), '\n#[cfg(test)] #[path="setup_test.rs"] mod setup_test;\n')
    copyFileSync(join(here, 'downloads.rs'), join(studio, 'downloads_test.rs'))
    appendFileSync(join(studio, 'models.rs'), '\n#[cfg(test)] #[path="downloads_test.rs"] mod downloads_test;\n')
    for (const id of ['core', 'studio', 'release'])
      copyFileSync(join(here, id + '.rs'), join(dir, 'tests', id + '.rs'))
    const routes = join(dir, 'protocol', 'tests')
    mkdirSync(routes)
    copyFileSync(join(here, 'routes.rs'), join(routes, 'routes.rs'))
    run(
      'cargo',
      [
        'test',
        '--locked',
        '-p',
        'fastllm-hub',
        '-p',
        'fastllm-protocol',
        '--tests',
        '--target-dir',
        join(local, 'hub-target'),
        ...args,
      ],
      { cwd: dir, env: { ...process.env, FASTLLM_HUB_HOME: join(dir, 'home') } },
    )
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
} else if (Object.hasOwn(groups, name) && !args.length) {
  if (name === 'ui') {
    try {
      createRequire(import.meta.url).resolve('ajv')
    } catch {
      throw Error(
        'Install the private Hub test dependencies from fastllm-acceptance with npm ci --ignore-scripts --prefix hub',
      )
    }
  }
  run(process.execPath, ['--test', ...groups[name].map((id) => join(here, id + '.mjs'))], {
    env: {
      ...process.env,
      FASTLLM_HUB_DIR: hubRoot,
      ...(process.env.FASTLLM_RUNTIME_DIR ? { FASTLLM_RUNTIME_DIR: runtime } : {}),
    },
  })
} else throw Error('Usage: node hub/run.mjs [ui|gateway|updates|server|media|rust [cargo flags]]')
