import { join, dirname } from 'node:path'
import { readFile, readdir, writeFile, mkdir, stat, rename } from 'node:fs/promises'
import { createHash, randomUUID } from 'node:crypto'
import { check, digest, exec } from './process.mjs'
import { build, libraryEnv, inspect, inspectReport } from './images.mjs'

const hash = (v) => createHash('sha256').update(JSON.stringify(v)).digest('hex')
const once = new Map()
function memo(key, fn) {
  if (!once.has(key)) once.set(key, fn())
  return once.get(key)
}
const file = (path) => memo(path, () => digest(path))
async function stamp(path) {
  const s = await stat(path, { bigint: true })
  return [path, s.dev, s.ino, s.size, s.mtimeNs, s.ctimeNs].map(String)
}
async function inventory(dir, tests = false) {
  if (!dir) return null
  return memo('inventory:' + dir, async () => {
    const entries = await readdir(dir, { withFileTypes: true })
    return Promise.all(
      entries
        .sort((a, b) => a.name.localeCompare(b.name))
        .filter((e) => !e.isDirectory() && (!tests || e.name.endsWith('.cmake')))
        .map(async (entry) => {
          const path = join(dir, entry.name)
          return tests || entry.name.endsWith('.json') ? [path, await file(path)] : stamp(path)
        }),
    )
  })
}
async function identity(cfg, e, sm) {
  const dir = build(cfg, e, sm)
  const cache = await readFile(join(dir, 'CMakeCache.txt'), 'utf8')
  const src = cache.match(/^CMAKE_HOME_DIRECTORY:INTERNAL=(.+)$/m)?.[1]
  const nvcc = cache.match(/^CMAKE_CUDA_COMPILER:FILEPATH=(.+)$/m)?.[1]
  check(src && nvcc, 'missing CMake compiler information')
  const spec = await readFile(join(src, 'acceptance.json'), 'utf8')
  const { library } = JSON.parse(spec)
  const exe = join(dir, e.id)
  const image = library ? join(dir, library) : exe
  const env = { ...libraryEnv(cfg, sm), CUDA_VISIBLE_DEVICES: '' }
  const instance = JSON.stringify([exe, env])
  const deps = memo('deps:' + instance, async () => {
    const raw = await exec('ldd', [exe], { env })
    check(!raw.includes('not found'), 'unresolved engine dependency')
    return Promise.all([...raw.matchAll(/(?:=> |^\s*)(\/[^\n]+?) \(0x/gm)].map((m) => stamp(m[1])))
  })
  const [binary, cubin, models, fp8, scripts, dso, tool, cmake, description] = await Promise.all([
    file(exe),
    file(image),
    inventory(e.model),
    inventory(e.fp8),
    inventory(join(cfg.runtime, 'acceptance'), true),
    deps,
    file(join(dirname(nvcc), 'cuobjdump')),
    memo('cmake', () => exec('cmake', ['--version'])),
    memo('describe:' + instance, () => exec(exe, ['--describe-json'], { env })),
  ])
  const key = hash([
    1,
    sm,
    dir,
    cache,
    spec,
    binary,
    cubin,
    models,
    fp8,
    scripts,
    dso,
    tool,
    cmake,
    description,
    env,
    process.env.LD_LIBRARY_PATH,
  ])
  return {
    path: join(cfg.cache, 'images', key + '.json'),
    binary,
    cubin,
    description: JSON.parse(description),
  }
}

// Developer mode only. The full and release runs always execute all planners.
export async function quickInspect(cfg, out, e, sm) {
  // HY planner evidence lives outside the cached Runtime image record.
  if (e.id === 'fasthy4flash' && e.model) return inspect(cfg, out, e, sm)
  let info
  try {
    info = await identity(cfg, e, sm)
  } catch {
    return inspect(cfg, out, e, sm)
  }
  const target = join(out, 'images', e.id, 'sm' + sm)
  try {
    const entry = JSON.parse(await readFile(info.path, 'utf8'))
    check(hash(entry.record) === entry.checksum, 'corrupt entry')
    const data = inspectReport(entry.record, e.id, sm, !!e.model)
    check(
      info.description.engine === e.id &&
        info.description.sm === entry.record.description.sm &&
        info.binary === data.exe &&
        info.cubin === data.image,
      'stale record',
    )
    await mkdir(target, { recursive: true })
    await writeFile(join(target, 'report.json'), JSON.stringify({ ...entry.record, reused: true }))
    return { ...data, reused: true, measured: entry.record.started }
  } catch {
    const data = await inspect(cfg, out, e, sm)
    check(info.binary === data.exe && info.cubin === data.image, 'engine changed during inspection')
    const record = JSON.parse(await readFile(join(target, 'report.json'), 'utf8'))
    await mkdir(dirname(info.path), { recursive: true, mode: 0o700 })
    const temp = info.path + '.' + randomUUID()
    await writeFile(temp, JSON.stringify({ record, checksum: hash(record) }))
    await rename(temp, info.path)
    return data
  }
}
