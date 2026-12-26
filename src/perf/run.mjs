import { isDeepStrictEqual } from 'node:util'
import { check, exec, pool } from '../process.mjs'
import { libraryEnv } from '../images.mjs'
import { device, idle, exclusive } from '../gpu.mjs'
import { prepare, finish } from './build.mjs'
import { parsePerf, parseCase, workload, suites } from './cases.mjs'

function source(ctx, kernel) {
  if (ctx.t.engine === 'fastdsv41') return ctx.main.path
  const suffix =
    ctx.t.engine === 'fastnano'
      ? 'grouped'
      : ctx.t.engine === 'fastmuse'
        ? 'gglinear'
        : kernel.includes('QSAScore')
          ? 'qwen4-index'
          : 'attention'
  const o = ctx.objects.find((o) => o.obj.endsWith('/' + suffix + '.cu.o'))
  check(o, 'missing instruction source ' + suffix)
  return o.path
}

// Only disassemble functions whose exact mangled name occurred in a live graph.
// This proves code presence in that function, not dynamic instruction counts.
async function instructions(obj, symbol) {
  const raw = await exec('cuobjdump', ['-sass', '-fun', symbol, obj], { outputLimit: 16 * 1024 * 1024 })
  const names = [...raw.matchAll(/^\s*Function\s*:\s*(\S+)/gm)].map((m) => m[1])
  check(names.length === 1 && names[0] === symbol, 'cannot verify machine code for ' + symbol)
  const tally = {}
  for (const m of raw.matchAll(
    /\/\*[0-9a-f]+\*\/\s+(?:@!?P\d+\s+)?(HMMA|IMMA|MMA|LDGSTS|HGMMA|UTCHMMA|UTCMMA)\b/gi,
  )) {
    const op = m[1].toUpperCase()
    tally[op] = (tally[op] ?? 0) + 1
  }
  return tally
}
export function applyProof(c, proof) {
  const [key, ...required] = c.asm
  c.instructions = proof
  c.asmKernel = key
  if (required.some((op) => !Number.isSafeInteger(proof[op]) || proof[op] < 1))
    c.issues.push('缺少指令 ' + required.join(' / '))
  else if (c.level === 3) c.level = 4
}
function validate(row) {
  const issues = row.data.cases.filter((c) => c.issues.length || c.level < c.expected)
  if (issues.length) {
    row.status = 'FAIL'
    row.error = issues.map((c) => c.id + ' ' + (c.issues.join('，') || '未达到目标融合等级')).join('\n')
    console.error('FAIL', row.engine, row.sm, row.error)
  }
}
export async function perf(cfg, report, work, add, test, persist) {
  const start = Date.now()
  const gpu = await device(cfg.gpu)
  const { uuid, ...summary } = gpu
  report.gpu = summary
  report.devices = [gpu.index]
  report.workload = workload
  report.compilation = { hits: 0, total: 0, warnings: [] }
  const supported = cfg.engines.filter((e) => {
    if (e.id !== 'fasthy4flash') return true
    report.compilation.warnings.push('FastHY4Flash 尚未配置独立性能基线，本轮不计入微基准。')
    return false
  })
  check(supported.length, 'no microbenchmark suite for the selected engine')
  const rows = supported.flatMap((e) =>
    e.targets.map((sm) => ({
      engine: e,
      row: add('perf', {
        engine: e.id,
        sm,
        gpu: gpu.index,
        simulate: sm !== gpu.sm,
        expected: suites(e.id).length,
      }),
    })),
  )
  await persist()
  const attempt = async (item, f) => {
    if (item.row.status !== 'PENDING') return
    try {
      await f()
    } catch (err) {
      await test(item.row, () => {
        throw err
      })
    }
  }
  const run = async (steps) => pool(steps, cfg.jobs, (fn) => fn())
  await run(
    rows.map(
      (item) => () =>
        attempt(item, async () => {
          item.ctx = await prepare(cfg, item.engine, item.row.sm, gpu.sm, work)
        }),
    ),
  )
  await run(rows.flatMap((item) => (item.ctx?.jobs ?? []).map((job) => () => attempt(item, job))))
  await run(
    rows.map(
      (item) => () =>
        attempt(item, async () => {
          const { ctx, row } = item
          ctx.objects.sort((a, b) => a.obj.localeCompare(b.obj))
          item.bin = await finish(ctx)
          row.toolkit = ctx.toolkit
          const products = [...ctx.objects, ...(ctx.main ? [ctx.main] : [item.bin])].filter((o) => !o.native)
          report.compilation.hits += products.filter((x) => x.cached).length
          report.compilation.total += products.length
        }),
    ),
  )
  report.prepareMs = Date.now() - start
  await persist()
  const ready = rows.filter((item) => item.bin && item.row.status === 'PENDING')
  if (!ready.length) return
  const gpuStart = Date.now()
  await exclusive(gpu, async (env) => {
    for (const { row, bin, ctx } of ready) {
      await test(row, async () => {
        const log = await exec('prlimit', ['--core=0', bin.bin, String(row.sm)], {
          env: { ...env, ...libraryEnv(cfg, row.sm) },
          cwd: ctx.dir,
          timeout: 60000,
        })
        const cases = parsePerf(log, row.engine, row.sm, gpu.sm)
        return { sha256: bin.sha256, cases }
      })
    }
    await idle(gpu, true)
  })
  report.gpuMs = Date.now() - gpuStart
  const audit = new Map()
  for (const { row, ctx } of ready) {
    for (const c of row.data?.cases ?? []) {
      if (!c.asm) continue
      const k = c.kernels.find((k) => k.symbol.includes(c.asm[0]))
      if (!k) {
        c.issues.push('缺少指令核对目标 ' + c.asm[0])
        continue
      }
      const obj = source(ctx, k.symbol)
      const key = obj + '/' + k.symbol
      if (!audit.has(key)) audit.set(key, { obj, symbol: k.symbol, cases: [] })
      audit.get(key).cases.push(c)
    }
  }
  const begin = Date.now()
  await pool([...audit.values()], Math.min(8, cfg.jobs), async ({ obj, symbol, cases }) => {
    try {
      const tally = await instructions(obj, symbol)
      for (const c of cases) applyProof(c, tally)
    } catch (err) {
      for (const c of cases) c.issues.push(err.message)
    }
  })
  for (const { row } of ready) if (row.data) validate(row)
  report.sassMs = Date.now() - begin
  report.released = true
}
function index(r) {
  const map = new Map()
  for (const t of r.rows) {
    const specs = suites(t.engine)
    check(
      t.kind === 'perf' &&
        t.status === 'PASS' &&
        specs.length &&
        t.expected === specs.length &&
        t.data?.cases?.length === specs.length &&
        /^[a-f0-9]{64}$/.test(t.data.sha256) &&
        t.toolkit &&
        t.gpu === r.gpu.index &&
        t.simulate === (t.sm !== r.gpu.sm) &&
        Number.isInteger(t.sm) &&
        t.sm <= r.gpu.sm,
      'incomplete performance evidence',
    )
    // Replay the same rules on the saved raw samples and graph evidence. Never
    // accept edited summary timings, missing instructions or relabelled rows.
    for (const c of t.data.cases) {
      const key = [t.engine, t.sm, c.id].join('/')
      const spec = specs.find((item) => item.id === c.id)
      check(spec, 'unknown performance input ' + key)
      const symbols = c.kernels.map((k) => [k.ptx, k.cubin, k.symbol].join('/')).join(',')
      const actual = parseCase(
        [r.gpu.sm, c.iters, c.replays, c.copies, c.clears, symbols, ...c.samples],
        spec,
        t.sm,
        r.gpu.sm,
        c.rounding,
      )
      if (actual.asm) applyProof(actual, c.instructions ?? {})
      else check(!c.instructions && !c.asmKernel, 'unexpected instruction evidence ' + key)
      check(
        !map.has(key) &&
          !actual.issues.length &&
          actual.level >= actual.expected &&
          Object.keys(actual).every((field) => isDeepStrictEqual(c[field], actual[field])),
        'bad performance measurement ' + key,
      )
      map.set(key, { t, c })
    }
  }
  check(map.size, 'empty performance matrix')
  return map
}
export function comparePerf(current, base, limit) {
  check(
    base?.schema === 'fastllm.acceptance.v1' &&
      base.status === 'PASS' &&
      base.released === true &&
      base.errors?.length === 0 &&
      base.selection?.mode === 'perf' &&
      base.workload === workload &&
      current.workload === workload,
    'invalid micro baseline',
  )
  for (const field of ['driver', 'sm', 'name', 'totalMiB', 'index'])
    check(current.gpu?.[field] != null && current.gpu[field] === base.gpu?.[field], 'different GPU or driver')
  const src = index(base),
    dst = index(current)
  check(isDeepStrictEqual([...src.keys()].sort(), [...dst.keys()].sort()), 'micro matrix changed')
  for (const [key, { t, c }] of dst) {
    const { t: old, c: ref } = src.get(key)
    check(
      t.toolkit === old.toolkit && t.simulate === old.simulate && c.replays === ref.replays,
      'incompatible baseline ' + key,
    )
    c.baseUs = ref.us
    c.change = 100 * (c.us / ref.us - 1)
    if (c.level < ref.level || c.launches > ref.launches || c.copies > ref.copies || c.clears > ref.clears)
      c.issues.push('融合退化或额外提交')
    if (c.us > ref.us * (1 + limit / 100))
      c.issues.push('延迟增加 ' + c.change.toFixed(1) + '%，允许 ' + limit + '%')
  }
  for (const t of current.rows) validate(t)
}
