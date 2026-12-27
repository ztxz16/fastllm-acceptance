import { resolve } from 'node:path'
import { check } from './process.mjs'

function keys(obj, list) {
  check(obj && typeof obj === 'object' && !Array.isArray(obj), 'expected object')
  for (const key of Object.keys(obj)) check(list.includes(key), 'unrecognized setting ' + key)
}
function path(p) {
  check(typeof p === 'string' && p.trim().length > 0, 'missing path')
  return resolve(p)
}
function targets(a) {
  check(
    Array.isArray(a) &&
      a.every((n) => Number.isInteger(n) && n >= 60 && n < 1000) &&
      new Set(a).size === a.length,
    'invalid or duplicate SM',
  )
}

export function config(raw) {
  const c = structuredClone(raw)
  keys(c, [
    'schema',
    'runtime',
    'images',
    'hub',
    'gpu',
    'jobs',
    'engines',
    'compute',
    'pressure',
    'compilers',
    'libraries',
    'cache',
    'paths',
    'packages',
    'workers',
    'features',
  ])
  check(c.schema === 1, 'expected matrix schema 1')
  c.runtime = path(c.runtime)
  c.jobs ??= 4
  check(Number.isInteger(c.jobs) && c.jobs >= 1 && c.jobs <= 16, 'jobs must be 1–16')
  c.engines ??= []
  c.compute ??= []
  c.pressure ??= []
  c.paths ??= []
  c.workers ??= []
  c.cache = path(c.cache ?? '.local/cache')
  check([c.engines, c.pressure, c.paths, c.workers].every(Array.isArray), 'invalid case list')
  check(
    c.workers.every((g) => Number.isInteger(g) && g >= 0) &&
      new Set([c.gpu, ...c.workers]).size === c.workers.length + 1,
    'invalid or duplicate worker GPU',
  )
  targets(c.compute)
  check(c.engines.length + c.compute.length > 0, 'empty matrix')
  if (c.gpu !== undefined || c.compute.length || c.pressure.length || c.paths.length)
    check(Number.isInteger(c.gpu) && c.gpu >= 0, 'explicit GPU index required')
  if (c.engines.length) c.images = path(c.images)
  if (c.features) {
    keys(c.features, ['catalog', 'sources', 'peer'])
    if (c.features.peer !== undefined)
      check(
        Number.isInteger(c.features.peer) && c.features.peer >= 0 && c.features.peer !== c.gpu,
        'invalid TP peer',
      )
    c.features.catalog = path(c.features.catalog)
    c.features.sources = path(c.features.sources)
  }
  if (c.pressure.length || c.packages || c.features) c.hub = path(c.hub)
  const ids = new Set()
  for (const e of c.engines) {
    keys(e, ['id', 'targets', 'model', 'fp8', 'build', 'draft'])
    if (e.draft !== undefined) {
      check(e.id === 'fastmuse', 'advanced draft directory is for FastMuse')
      e.draft = path(e.draft)
    }
    check(
      /^[a-z][a-z0-9_-]*$/.test(e.id) && typeof e.id === 'string' && !ids.has(e.id),
      'invalid or duplicate engine',
    )
    ids.add(e.id)
    targets(e.targets)
    check(e.targets.length, 'missing engine targets')
    if (e.build !== undefined)
      check(typeof e.build === 'string' && /^[a-z0-9_-]+$/i.test(e.build), 'invalid build directory')
    if (e.model !== undefined) e.model = path(e.model)
    if (e.fp8 !== undefined) e.fp8 = path(e.fp8)
    if (e.id === 'fastq4' && e.model) check(e.fp8, 'FastQ4 planning requires fp8')
  }
  const seen = new Set()
  for (const p of c.paths) {
    keys(p, [
      'id',
      'name',
      'model',
      'draft',
      'tokenizer',
      'mtpFile',
      'precision',
      'rules',
      'tokens',
      'digest',
      'timeoutSeconds',
    ])
    if (p.timeoutSeconds !== undefined)
      check(
        Number.isInteger(p.timeoutSeconds) && p.timeoutSeconds > 0 && p.timeoutSeconds <= 1800,
        'invalid path deadline',
      )
    check(
      ids.has(p.id) && ['fastq4', 'fastmuse', 'fastnano', 'fastdsv41'].includes(p.id),
      'unknown path engine',
    )
    check(
      typeof p.name === 'string' && /^[a-z0-9_-]+$/.test(p.name) && !seen.has(p.name),
      'invalid or duplicate path name',
    )
    seen.add(p.name)
    for (const field of ['model', 'draft', 'tokenizer', 'mtpFile'])
      if (p[field] != null) p[field] = path(p[field])
    p.model ??= c.engines.find((e) => e.id === p.id).model
    check(p.model && (p.id !== 'fastmuse' || p.draft), 'missing path model or draft')
    if (p.precision)
      check(p.id === 'fastq4' && ['fp8', 'w4a4', 'w4a8'].includes(p.precision), 'unsupported path precision')
    if (p.tokens != null)
      check([16, 32, 64].includes(p.tokens) && ['fastq4', 'fastmuse'].includes(p.id), 'invalid token count')
    if (p.digest != null)
      check(['fastq4', 'fastmuse'].includes(p.id) && /^[a-f0-9]{64}$/.test(p.digest), 'invalid golden digest')
    check(
      Array.isArray(p.rules) && p.rules.length > 0 && new Set(p.rules).size === p.rules.length,
      'empty or duplicate path rules',
    )
    for (const rule of p.rules)
      check(
        ['replay', 'gdn', 'moe', 'iq3', 'kv', 'strict', 'prefix', 'streamed'].includes(rule),
        'unknown path rule',
      )
    if (p.rules.includes('prefix')) check(p.id === 'fastq4', 'prefix comparison requires FastQ4')
  }
  if (c.packages !== undefined) {
    const p = c.packages
    keys(p, ['folder', 'key', 'channel', 'floor', 'upgrade', 'previous'])
    p.folder = path(p.folder)
    p.key = path(p.key)
    check(
      ['preview', 'stable'].includes(p.channel) && Number.isSafeInteger(p.floor) && p.floor > 0,
      'invalid release channel or floor',
    )
    check(c.engines.length > 0, 'packages require image checks')
    if (p.upgrade != null) {
      check(
        c.pressure.some((t) => t.id === p.upgrade && t.action === 'bench'),
        'upgrade requires a benchmark',
      )
      p.previous = path(p.previous)
    } else check(p.previous === undefined, 'previous requires upgrade')
  }
  seen.clear()
  for (const p of c.pressure) {
    keys(p, ['id', 'freeMiB', 'expect', 'action'])
    const key = p.id + '-' + p.freeMiB
    check(!seen.has(key) && c.engines.find((e) => e.id === p.id)?.model, 'duplicate case or missing model')
    seen.add(key)
    check(Number.isInteger(p.freeMiB) && p.freeMiB >= 2048, 'invalid pressure budget')
    check(
      ['gpu', 'hybrid', 'shortage'].includes(p.expect) &&
        ['plan', 'bench'].includes(p.action) &&
        !(p.expect === 'shortage' && p.action === 'bench'),
      'invalid pressure action or expectation',
    )
  }
  if (c.compilers !== undefined) {
    keys(c.compilers, c.compute.map(String))
    for (const key in c.compilers) c.compilers[key] = path(c.compilers[key])
  }
  if (c.libraries !== undefined) {
    keys(
      c.libraries,
      c.engines.flatMap((e) => e.targets.map(String)),
    )
    for (const key in c.libraries) c.libraries[key] = path(c.libraries[key])
  }
  return c
}
