import { createHash } from 'node:crypto'
import { readFile, writeFile } from 'node:fs/promises'
import { join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { digest, check, exec, pool } from '../process.mjs'
import { cachedBuild, compilerPath } from '../cache.mjs'
import { build } from '../images.mjs'

const here = fileURLToPath(new URL('.', import.meta.url))
const hash = (x) => createHash('sha256').update(JSON.stringify(x)).digest('hex')
const once = new Map()
const memo = (key, fn) => {
  if (!once.has(key)) once.set(key, fn())
  return once.get(key)
}
const file = (path) =>
  memo('hash:' + path, async () =>
    /\.(h|hpp|cuh|inc|inl|tcc)$/.test(path)
      ? createHash('sha256')
          .update(await readFile(path))
          .digest('hex')
      : digest(path),
  )
const run = (dir, ...args) =>
  exec('ninja', args, { cwd: dir, env: { CUDA_VISIBLE_DEVICES: '' }, timeout: 240000 })
const read = (path) => readFile(path, 'utf8')
export async function tree(cfg, e, sm) {
  const dir = build(cfg, e, sm)
  return memo('tree:' + dir, async () => {
    const cache = await read(join(dir, 'CMakeCache.txt'))
    const source = cache.match(/^CMAKE_HOME_DIRECTORY:INTERNAL=(.+)$/m)?.[1]
    const cxx = cache.match(/^CMAKE_CXX_COMPILER:FILEPATH=(.+)$/m)?.[1]
    const ninja = cache.includes('CMAKE_GENERATOR:INTERNAL=Ninja')
    if (!ninja) return { dir, engine: e.id, sm, ninja }
    check(source && cxx, 'missing CMake source or compiler for ' + e.id)
    const manifest = JSON.parse(await read(join(source, 'acceptance.json')))
    check(manifest.engine === e.id, 'engine source mismatch')
    return { dir, source, cxx, engine: e.id, library: manifest.library, sm, ninja }
  })
}

// Use an explicit manifest path to prevent Ninja from regenerating CMake
// during inspection. Evaluate CONFIGURE_DEPENDS in a private copy; the
// normal VerifyGlobs script touches a stamp inside the engine build.
export function fresh(t, work) {
  return memo('fresh:' + t.dir, async () => {
    check(t.ninja, 'L1 needs an existing CMake Ninja build for ' + t.engine)
    let manifest = join(t.dir, 'build.ninja')
    const raw = await read(manifest)
    if (raw.includes(': VERIFY_GLOBS')) {
      const globs = join(t.dir, 'CMakeFiles/VerifyGlobs.cmake')
      const tmp = join(work, 'glob-' + hash(t.source) + '.cmake')
      const script = (await read(globs)).replace(
        /file\(TOUCH_NOCREATE [^\n]+/g,
        'message(FATAL_ERROR "source list changed")',
      )
      check(
        !script.includes('TOUCH_NOCREATE') && script.includes('source list changed'),
        'unknown CMake glob format',
      )
      await memo('glob:' + script, async () => {
        const path = tmp + '.' + hash(script)
        await writeFile(path, script)
        await exec('cmake', ['-P', path], { cwd: t.dir })
      })
      manifest = join(work, 'check-' + hash(t.dir) + '.ninja')
      const updated = raw.replace(/^(build build\.ninja: RERUN_CMAKE) [^\n|]+cmake\.verify_globs \|/m, '$1 |')
      check(updated !== raw, 'unexpected Ninja glob dependency')
      await writeFile(manifest, updated)
    }
    const status = await run(
      t.dir,
      '-n',
      '-f',
      manifest,
      'build.ninja',
      t.engine,
      ...(t.library ? [t.library] : []),
    )
    check(
      status.trim() === 'ninja: no work to do.',
      'outdated build, rebuild ' + t.engine + ' sm' + t.sm + ' first\n' + status.slice(0, 280),
    )
    return true
  })
}

// The engine is always checked first. Only the declared standalone test targets
// may be built. The release executable and its runtime stay untouched.
export async function nativeTargets(t, targets, cfg) {
  const args = ['-f', join(t.dir, 'build.ninja')]
  const pending = await run(t.dir, ...args, '-n', ...targets)
  const dirty = pending.trim() !== 'ninja: no work to do.'
  if (dirty) {
    const jobs = pending.trim().split('\n')
    check(
      jobs.every((line) =>
        targets.some(
          (target) =>
            line.includes('CMakeFiles/' + target + '.dir/') || line.endsWith('executable ' + target),
        ),
      ),
      'unexpected prerequisite, prepare engine targets before L1: ' + pending.slice(0, 380),
    )
    await run(t.dir, ...args, '-j', String(Math.min(3, cfg.jobs)), ...targets)
  }
  return Promise.all(
    targets.map(async (name) => {
      const bin = join(t.dir, name)
      return { bin, sha256: await digest(bin), cached: !dirty }
    }),
  )
}

export function q4Link(t) {
  return memo('q4:' + t.dir, async () => {
    const command = (target) => run(t.dir, '-t', 'commands', '-s', target)
    const [compiler, linker] = await Promise.all([
      command('CMakeFiles/fastq4core.dir/app/engine.cpp.o'),
      command(t.library),
    ])
    const flags = compiler.split(' -MD ')[0].trim().split(/\s+/)
    check(compiler.includes(' -MD ') && flags.shift() === t.cxx, 'unsupported Q4 compiler recipe')
    const parts = linker.trim().split(/\s+/)
    const pos = parts.indexOf('-o')
    check(pos > 0 && parts[pos + 1] === t.library && parts.at(-2) === '&&', 'unexpected Q4 link recipe')
    const inputs = parts.slice(pos + 2, -2).filter((x) => !x.startsWith('-Wl,-rpath,'))
    const wrap = parts.filter((s) => s.startsWith('-Wl,--wrap='))
    check(
      wrap.includes('-Wl,--wrap=malloc') && wrap.includes('-Wl,--wrap=cudaMalloc'),
      'FastQ4 allocator guard missing',
    )
    check(
      inputs.every((s) => /^[A-Za-z0-9_./:+,=-]+$/.test(s)) &&
        inputs.some((x) => x.endsWith('app/memory.cpp.o')),
      'unsupported Q4 input list',
    )
    const libs = inputs.filter((x) => !x.endsWith('.o') && !x.endsWith('.a'))
    return { flags: [...flags, '-I' + t.source], wrap, inputs, libs }
  })
}

// Compiler dependency scanning includes the selected engine headers. Hash
// link inputs as well, so an incremental relink cannot reuse an old test.
export async function buildCpp(t, cfg, work, name, src, options = [], libs = []) {
  const bin = join(work, 'test-' + name)
  const flags = [
    ...options,
    '-std=c++17',
    '-O1',
    '-UNDEBUG',
    '-fno-builtin',
    '-pthread',
    '-I' + join(cfg.runtime, 'include'),
  ]
  const opts = { cwd: t.dir, env: { CUDA_VISIBLE_DEVICES: '' } }
  const run = (...args) => exec(t.cxx, [...flags, ...args], opts)
  const compile = () => run(src, ...libs, '-o', bin)
  let cached = false
  if (cfg.rebuild) await compile()
  else {
    const raw = await run('-M', '-MT', 'test', src)
    const headers = raw
      .replace(/\\\r?\n/g, ' ')
      .replace(/^test:\s*/, '')
      .trim()
      .split(/(?<!\\)\s+/)
      .map((s) => s.replace(/\\ /g, ' '))
    const dependencies = [
      ...new Set(
        [...headers, ...libs.filter((x) => !x.startsWith('-')), t.cxx].map((path) => resolve(t.dir, path)),
      ),
    ]
    const sums = new Array(dependencies.length)
    await pool([...dependencies.keys()], 12, async (i) => {
      sums[i] = await file(dependencies[i])
    })
    const stable = (s) => s.replace(work + '/', './')
    const key = hash([
      'l1-v2',
      flags.map(stable),
      libs.map(stable),
      dependencies.map(stable),
      sums,
      process.env.LIBRARY_PATH,
      compilerPath(),
    ])
    cached = await cachedBuild(cfg.cache, key, bin, compile)
  }
  return { bin, cached, sha256: await digest(bin) }
}

export async function custom(t, cfg, work, name) {
  const include = ['-I' + t.source, '-I' + join(t.source, 'include')]
  if (name === 'nano-policy' || name === 'dspark-policy') {
    if (name === 'nano-policy') include.push('-DL1_NANO')
    return buildCpp(t, cfg, work, name, join(here, 'policies.cpp'), include)
  }
  if (['draft', 'pages', 'memory_budget'].includes(name)) {
    return buildCpp(
      t,
      cfg,
      work,
      name,
      join(cfg.runtime, 'tests', name + '.cpp'),
      [],
      ['flrt/libflrt_host.a', '-ldl'],
    )
  }
  const { flags, wrap, inputs, libs } = await q4Link(t)
  if (name === 'numeric' || name === 'mtp-shards') {
    const src = name === 'numeric' ? join(here, 'numeric.cpp') : join(t.source, 'tests/mtp.cpp')
    return buildCpp(t, cfg, work, name, src, flags, [...inputs, ...wrap])
  }
  check(name === 'memory' || name === 'verify', 'unknown Q4 check')
  return buildCpp(t, cfg, work, name, join(t.source, 'tests', name + '.cpp'), flags, [
    join(t.dir, t.library),
    '-Wl,-rpath,' + t.dir,
    ...libs,
    ...wrap,
  ])
}
