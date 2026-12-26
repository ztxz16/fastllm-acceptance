import { readFile } from 'node:fs/promises'
import { join } from 'node:path'
import { check, digest, exec, pool } from './process.mjs'
import { inspect, build, libraryEnv } from './images.mjs'
import { fresh, tree } from './l1/build.mjs'
import { unitRows, enqueueUnits, runUnit } from './l1/suite.mjs'
import { device, idle, exclusive, compile, runProbes, probeResult, withBudget, probes } from './gpu.mjs'
import { exercise } from './hub.mjs'
import { pathCase } from './paths.mjs'
import { checkCoverage, openCatalog, upgrade } from './packages.mjs'
import { quickInspect } from './incremental.mjs'

export function select(cfg, v) {
  const total = cfg.pressure.length + cfg.paths.length
  const focused = v.engine !== undefined || v.sm !== undefined
  check(!v.perf || !(v.quick || v.l1 || v.lite || v.release), '--perf is a standalone check')
  check(!v.lite || (v.quick && !v.release && !v.l1), '--lite requires --quick and excludes L1')
  if (v.l1) v = { ...v, quick: true }
  if (v.quick || v.single || v.perf) cfg.workers = []
  check(
    !v.release ||
      (!v.quick &&
        !focused &&
        cfg.packages?.upgrade &&
        cfg.paths.length &&
        cfg.compute.length &&
        cfg.engines.every((e) => e.model)),
    'release requires full matrix, upgrade, models, paths and probes',
  )
  if (v.engine !== undefined) {
    cfg.engines = cfg.engines.filter((e) => e.id === v.engine)
    check(cfg.engines.length, 'unknown engine')
    cfg.pressure = cfg.pressure.filter((t) => t.id === v.engine)
    cfg.paths = cfg.paths.filter((t) => t.id === v.engine)
    cfg.compute = []
    if (cfg.packages?.upgrade !== v.engine && cfg.packages) {
      delete cfg.packages.upgrade
      delete cfg.packages.previous
    }
  }
  if (v.sm !== undefined) {
    const sm = Number(v.sm)
    cfg.compute = cfg.compute.filter((t) => t === sm)
    for (const e of cfg.engines) e.targets = e.targets.filter((t) => t === sm)
    cfg.engines = cfg.engines.filter((e) => e.targets.length)
    check(cfg.compute.length + cfg.engines.length > 0, 'SM absent from matrix')
    check(!v.engine || cfg.engines.length, 'engine does not support requested SM')
  }
  if (v.quick || v.perf) {
    check(!v.quick || !v.baseline, 'quick mode cannot compare model benchmarks')
    if (v.perf) check(cfg.engines.length && Number.isInteger(cfg.gpu), '--perf requires engines and a GPU')
    cfg.pressure = []
    cfg.paths = []
    delete cfg.packages
  }
  cfg.rebuild = v.rebuild
  const l1 = !!(
    v.release ||
    v.l1 ||
    (v.quick && !v.lite && !focused && cfg.engines.length && cfg.compute.length)
  )
  if (l1) check(cfg.engines.length && Number.isInteger(cfg.gpu), 'L1 requires engines and a physical GPU')
  return {
    l1,
    mode: v.perf ? 'perf' : v.quick ? 'quick' : focused ? 'focused' : v.release ? 'release' : 'matrix',
    omittedModels: total - cfg.paths.length - cfg.pressure.length,
    engine: v.engine,
    sm: v.sm,
  }
}

export function distribute(tasks, n) {
  const lanes = Array.from({ length: n }, () => [])
  const cost = (t) =>
    ({ bench: 10, paths: 6, plan: 1, probe: 0.2, unit: t.name === 'test_kernels' ? 3 : 1 })[t.kind] ?? 1
  const weights = Array(n).fill(0)
  for (const task of [...tasks].sort((a, b) => cost(b) - cost(a))) {
    const i = weights.indexOf(Math.min(...weights))
    lanes[i].push(task)
    weights[i] += cost(task)
  }
  return lanes
}

async function cards(cfg, count, report) {
  if (!count) return []
  const first = await device(cfg.gpu)
  const { uuid, ...summary } = first
  report.gpu = summary
  const gpus = [first]
  if (count === 1) {
    report.devices = [first.index]
    return gpus
  }
  for (const g of await Promise.all(cfg.workers.map(device))) {
    if (gpus.length >= count) break
    if (g.usedMiB >= 100 || !['name', 'sm', 'totalMiB', 'driver'].every((k) => g[k] === first[k])) continue
    gpus.push(g)
  }
  report.devices = gpus.map((g) => g.index)
  return gpus
}

export async function schedule(cfg, report, out, work, add, test, persist) {
  const images = cfg.engines.flatMap((e) =>
    e.targets.map((sm) => add('image', { engine: e.id, sm, simulate: !!e.model })),
  )
  const probesList = cfg.compute.flatMap((sm) =>
    Object.keys(probes).map((name) => add('probe', { sm, name })),
  )
  const units = report.selection.l1 ? unitRows(cfg, add) : []
  const q4 = cfg.engines.find((e) => e.id === 'fastq4')
  if (units.length && q4)
    for (const sm of q4.targets) probesList.push(add('probe', { sm, name: 'branches', engine: 'fastq4' }))
  const tasks = new Map()
  for (const t of units.filter((r) => r.device === 'GPU')) tasks.set(t, {})
  for (const p of cfg.pressure)
    tasks.set(add(p.action, { engine: p.id, freeMiB: p.freeMiB, expect: p.expect }), p)
  for (const p of cfg.paths) tasks.set(add('paths', { engine: p.id, name: p.name, rules: p.rules }), p)
  const gpus = await cards(cfg, tasks.size + Number(probesList.length > 0), report)
  const sm = report.gpu?.sm
  if (report.selection.mode === 'release') {
    check(cfg.compute.includes(sm), 'release requires native probes')
    const targets = new Set(cfg.engines.flatMap((e) => e.targets))
    for (const t of targets) check(cfg.compute.includes(t), 'missing compute target ' + t)
    check(
      cfg.engines.every((e) => e.targets.includes(sm)),
      'missing native target',
    )
  }
  if (tasks.size && report.selection.sm) check(+report.selection.sm === sm, 'use --quick for a non-native SM')
  const imageFor = (r) => images.find((t) => t.engine === r.engine && t.sm === sm)
  for (const r of tasks.keys()) {
    check(imageFor(r), 'missing native image for ' + r.engine)
    r.sm = sm
  }
  const cpu = []
  const reserve = { name: 'reserve', sm }
  const builds = cfg.pressure.length ? [reserve, ...probesList] : probesList
  const binaries = new Map()
  if (units.length) enqueueUnits(cfg, work, sm, units, cpu, binaries, test)
  report.toolkits = {}
  report.compilation = { hits: 0, total: builds.length, warnings: [] }
  const tools = new Map()
  for (const r of builds) {
    const nvcc = cfg.compilers?.[r.sm] ?? 'nvcc'
    if (!tools.has(nvcc)) tools.set(nvcc, await exec(nvcc, ['--version']))
    report.toolkits[r.sm] = tools.get(nvcc).match(/release (.+)/)?.[1] ?? tools.get(nvcc).trim()
  }
  const start = Date.now()
  if (cfg.pressure.length || cfg.packages) report.hub = await digest(cfg.hub)
  const packs = new Map()
  let release
  if (cfg.packages) {
    release = await openCatalog(cfg, work)
    report.catalog = {
      sha256: release.current.hash,
      channel: release.current.cat.channel,
      sequence: release.current.cat.sequence,
      previous: release.prior?.hash,
      rehearsal: release.current.rehearsal,
    }
    for (const e of cfg.engines) {
      const dir = build(cfg, e, e.targets[0])
      const source = (await readFile(join(dir, 'CMakeCache.txt'), 'utf8')).match(
        /^CMAKE_HOME_DIRECTORY:INTERNAL=(.+)$/m,
      )?.[1]
      const spec = JSON.parse(await readFile(join(source, 'acceptance.json'), 'utf8'))
      for (const r of images.filter((t) => t.engine === e.id && (!spec.primary || spec.primary === t.sm)))
        packs.set(r, add('package', { engine: e.id, sm: r.sm }))
    }
    check(packs.size > 0, 'no installable Hub target')
    if (report.selection.mode === 'release') checkCoverage(release.current.cat, packs.keys())
  }
  await persist()
  // Long compile jobs first. Image and package checks share the bounded CPU queue.
  for (const r of builds) {
    cpu.push(async () => {
      try {
        const source = r.name === 'branches' ? (await tree(cfg, q4, r.sm)).source : undefined
        if (r.name === 'branches') check(source, 'FastQ4 branch checks require a CMake Ninja build')
        const binary = await compile(cfg, work, sm, r.sm, r.name, source)
        binaries.set(r, binary)
        if (binary.cached) report.compilation.hits++
        if (binary.cacheError) report.compilation.warnings.push(binary.cacheError)
      } catch (e) {
        r.status = 'FAIL'
        r.error = e.message
        console.error('FAIL', r.name, r.sm, e.message)
      }
    })
  }
  for (const r of images)
    cpu.push(async () => {
      const inspectOne = report.selection.mode === 'quick' && !cfg.rebuild ? quickInspect : inspect
      const engine = cfg.engines.find((e) => e.id === r.engine)
      await test(r, async () => {
        if (report.selection.l1 || report.selection.mode === 'quick') {
          const t = await tree(cfg, engine, r.sm)
          if (!t.ninja && !report.selection.l1) {
            r.fresh = false
            return inspect(cfg, out, engine, r.sm)
          }
          r.fresh = await fresh(t, work)
        }
        return inspectOne(cfg, out, engine, r.sm)
      })
      const p = packs.get(r)
      if (p)
        await test(p, async () => {
          check(r.status === 'PASS', 'cannot stage unverified image')
          return release.inspect(r.engine, r.sm, r.data)
        })
    })
  await pool(cpu, cfg.jobs, (fn) => fn())
  report.imageHits = images.filter((r) => r.data?.reused).length
  report.prepareMs = Date.now() - start
  await persist()
  if (!gpus.length) return
  const lanes = distribute(
    [...tasks.keys()].filter((r) => r.status === 'PENDING'),
    gpus.length,
  )
  lanes.at(-1).push(...probesList.filter((r) => binaries.has(r)))
  const ran = await Promise.allSettled(
    lanes.map(async (lane, i) => {
      const card = gpus[i]
      await exclusive(card, async (env) => {
        const batch = lane.filter((t) => t.kind === 'probe')
        if (batch.length) {
          const begin = Date.now()
          try {
            const parts = await runProbes(work, batch, binaries, env)
            for (const [j, r] of batch.entries()) {
              r.gpu = card.index
              await test(r, () => probeResult(binaries.get(r), r.name, r.sm, parts[j]))
              delete r.ms
            }
          } catch (e) {
            for (const r of batch) {
              r.status = 'FAIL'
              r.error = e.message
            }
          }
          report.probeMs = Date.now() - begin
        }
        for (const r of lane) {
          r.gpu = card.index
          if (r.kind === 'probe') continue
          await test(r, async () => {
            const a = imageFor(r)
            check(a.status === 'PASS' && !a.data.cli, 'native engine image not verified')
            const item = tasks.get(r)
            if (r.kind === 'unit') {
              check(binaries.has(r), 'native test missing')
              return runUnit(r, binaries.get(r), { ...env, ...libraryEnv(cfg, sm) })
            }
            if (r.kind === 'paths') {
              await idle(card, true)
              return pathCase(cfg, item, card, env, a.data)
            }
            check(binaries.has(reserve), reserve.error ?? 'reservation helper unavailable')
            const run = (p, home) =>
              withBudget(card, env, binaries.get(reserve).bin, r.freeMiB, (live) =>
                exercise(cfg, work, p, live, env, a.data, home),
              )
            if (item.action === 'bench' && cfg.packages?.upgrade === r.engine) {
              check(packs.get(a)?.status === 'PASS', 'candidate package not verified')
              return upgrade(
                cfg,
                work,
                release,
                r.engine,
                sm,
                env,
                (home) => run({ ...item, action: 'health' }, home),
                (home) => run(item, home),
              )
            }
            return run(item)
          })
          await persist()
        }
        await idle(card, true)
      })
    }),
  )
  const error = ran.find((r) => r.status === 'rejected')
  if (error) throw error.reason
  report.released = true
  report.gpuMs = Date.now() - start - report.prepareMs
}
