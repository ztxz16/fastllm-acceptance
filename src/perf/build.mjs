import { fileURLToPath } from 'node:url'
import { join, dirname } from 'node:path'
import { readFile, writeFile, mkdir } from 'node:fs/promises'
import { digest, check, exec } from '../process.mjs'
import { cachedBuild, cacheKey } from '../cache.mjs'
import { tree, fresh, q4Link, buildCpp } from '../l1/build.mjs'
import { fixture } from './fixtures.mjs'

const here = fileURLToPath(new URL('.', import.meta.url))
const read = (f) => readFile(f, 'utf8')
const q4 = [
  'moe/moe-gguf-cache',
  'cuda_core',
  'attention/attention',
  'models/qwen4-index',
  'models/qwen4-gdn',
  'moe/moe-fp8',
]
const targets = {
  fastnano: 'fastnano_micro', fastmuse: 'test_gglinear', fastdsv41: 'grouped_test', fasthy4flash: 'grouped_test',
}
const units = {
  fastq4: q4.map((s) => 'src/devices/cuda/' + s + '.cu'),
  fastnano: ['src/attention.cu', 'src/grouped.cu'],
  fastmuse: ['src/gglinear.cu'],
  fastdsv41: [],
  fasthy4flash: [],
}
const safe = /^[-\w+/:.,=]+$/
export function recipe(db, path, sm, physical, sharedFixture = false) {
  const record = db.find((x) => x.file === path)
  check(record, 'missing compile command for ' + path)
  const words = record.command.trim().split(/\s+/)
  const cc = words.shift()
  const i = words.indexOf('-o')
  check(i >= 0 && words.includes('-c') && words.includes(path), 'invalid compile recipe')
  const obj = words.splice(i, 2)[1]
  let args = words.filter((s) => s !== path && s !== '-c')
  // CMake emits a separate forward-compatible PTX image alongside Hy4's SM120f cubin.
  if (path.endsWith('/tests/kernels.cu') && sm === 120 && physical === 120) {
    args = args.filter((s) => s !== '"--generate-code=arch=compute_120,code=[compute_120]"')
    args = args.map((s) => s === '"--generate-code=arch=compute_120,code=[compute_120,sm_120]"'
      ? '--generate-code=arch=compute_120,code=sm_120' : s)
  }
  check(
    [cc, obj, ...args].every((s) => safe.test(s)),
    'unsupported quoting in ' + path,
  )
  if (path.endsWith('.cu')) {
    const arch = args.filter((x) => x.startsWith('-arch=') || x.startsWith('--generate-code='))
    check(arch.length === 1, 'expected a single CUDA image for ' + path)
    const native = arch[0].match(/^(?:-arch=|--generate-code=arch=compute_\d+[af]?,code=)sm_(\d+)([af]?)$/)
    check(native && (sharedFixture || +native[1] === sm), 'compute target mismatch ' + path)
    if (arch[0].startsWith('--generate-code='))
      check(
        arch[0].includes('compute_' + native[1] + native[2] + ','),
        'inconsistent virtual architecture ' + path,
      )
    const suffix = sm === physical && +native[1] === sm ? native[2] : ''
    const target = '--generate-code=arch=compute_' + sm + suffix + ',code=sm_' + physical + suffix
    args = args.map((x) => (x === arch[0] ? target : x))
  }
  return { cc, args, obj }
}
async function object(ctx, path, generated) {
  const { t, cfg, dir, db, sm, physical } = ctx
  const src = join(t.source, path)
  // Only DSV41 shares one fixture recipe across its multi-image library.
  const { cc, args, obj } = recipe(db, src, sm, physical, !!generated && t.engine === 'fastdsv41')
  const cuda = path.endsWith('.cu')
  if (!generated && sm === physical) return { obj, path: join(t.dir, obj), cached: true, native: true }
  const stem = path.replaceAll('/', '-')
  const out = join(dir, stem + '.o')
  if (generated) {
    const copy = join(dir, stem)
    await writeFile(copy, generated)
    args.push('-I' + dirname(src), '-I' + here, '-UNDEBUG', copy)
  } else args.push(src)
  if (cuda) args.push('-DQA_TARGET_SM=' + sm, '-include', join(here, 'target.cuh'))
  const run = (...a) =>
    exec(cc, [...args, ...a], { cwd: dir, env: { CUDA_VISIBLE_DEVICES: '' }, timeout: 360000 })
  const compile = () => run('-c', '-o', out)
  let cached = false
  if (cfg.rebuild) await compile()
  else {
    const key = await cacheKey(cc, args, dir, cuda)
    cached = await cachedBuild(cfg.cache, key, out, compile, false)
  }
  return { obj, path: out, cached }
}
export async function prepare(cfg, engine, sm, physical, work) {
  check(sm <= physical, 'compute target exceeds physical GPU')
  check(units[engine.id], 'missing micro adapter for ' + engine.id)
  const dir = join(work, engine.id + '-' + sm)
  await mkdir(dir, { recursive: true })
  const t = await tree(cfg, engine, sm)
  await fresh(t, work)
  const db = JSON.parse(await read(join(t.dir, 'compile_commands.json')))
  const compiler = db
    .find((x) => x.file.endsWith('.cu'))
    ?.command.trim()
    .split(/\s+/)[0]
  check(compiler, 'missing CUDA compiler for ' + engine.id)
  const toolkit = (await exec(compiler, ['--version'])).match(/release (.+)/)?.[1]
  check(toolkit, 'missing NVCC identity')
  const ctx = { t, cfg, dir, db, sm, physical, toolkit, objects: [] }
  ctx.jobs = units[engine.id].map((path) => async () => ctx.objects.push(await object(ctx, path)))
  return ctx
}
export async function finish(ctx) {
  const { t, cfg, sm, physical, dir, objects } = ctx
  if (t.engine === 'fastq4') {
    const { flags, inputs, wrap: originalWrap } = await q4Link(t)
    const wrap = [...originalWrap]
    const map = new Map(objects.map((o) => [o.obj, o.path]))
    check(
      map.size === q4.length && [...map.keys()].every((o) => inputs.includes(o)),
      'Q4 benchmark did not replace all CUDA units',
    )
    const libs = inputs.map((o) => map.get(o) ?? o)
    const props = ctx.toolkit.startsWith('12.') ? 'cudaGetDeviceProperties_v2' : 'cudaGetDeviceProperties'
    if (sm !== physical) wrap.push('-Wl,--wrap=cudaDeviceGetAttribute', '-Wl,--wrap=' + props)
    return buildCpp(
      t,
      cfg,
      dir,
      'perf',
      join(here, '../l1/numeric.cpp'),
      [...flags, '-DQA_PERF', '-DQA_TARGET_SM=' + sm, '-DQA_PHYSICAL_SM=' + physical],
      [...libs, ...wrap],
    )
  }
  return linkFixture(ctx)
}

async function linkFixture(ctx) {
  const { t, dir, objects } = ctx
  const target = targets[t.engine]
  const { path, code } = await fixture(t)
  const main = await object(ctx, path, code)
  ctx.main = main
  const recipe = (await exec('ninja', ['-t', 'commands', '-s', target], { cwd: t.dir })).trim().split(/\s+/)
  check(
    recipe[1] === '&&' && recipe.at(-2) === '&&' && recipe.includes(main.obj),
    'unsupported ' + target + ' recipe',
  )
  const flags = recipe
    .slice(3, -2)
    .filter(
      (x) =>
        !x.startsWith('-Wl,-rpath,') &&
        x !== target &&
        x !== '-o' &&
        x !== main.obj &&
        !(t.engine === 'fasthy4flash' && x.startsWith('CMakeFiles/grouped_test.dir/tests/')) &&
        !x.endsWith('/dsv41_grouped.cu.o'),
    )
    .map((x) => x.replaceAll('"', ''))
  check(
    flags.every((x) => safe.test(x)),
    'unrecognized link input for ' + target,
  )
  const bin = join(dir, 'test-' + target)
  await exec(t.cxx, [main.path, ...objects.map((o) => o.path), ...flags, '-o', bin], { cwd: t.dir })
  return { bin, sha256: await digest(bin), cached: main.cached && objects.every((o) => o.cached) }
}
