import { parseArgs } from 'node:util'
import { readFile, writeFile, mkdir, mkdtemp, rename, rm } from 'node:fs/promises'
import { resolve, join, dirname } from 'node:path'
import { check, digest, trapSignals, signal } from './src/process.mjs'
import { config } from './src/config.mjs'
import { select, schedule } from './src/schedule.mjs'
import { compare } from './src/baseline.mjs'
import { html } from './src/report.mjs'
import { summarize } from './src/features/matrix.mjs'
import { perf, comparePerf } from './src/perf/run.mjs'
import { checkPerfMatrix, microView, policy, validateReference } from './src/release.mjs'

const json = async (file) => JSON.parse(await readFile(file, 'utf8'))
async function main() {
  const { values: v } = parseArgs({
    options: {
      config: { type: 'string' },
      out: { type: 'string' },
      baseline: { type: 'string' },
      'max-drop': { type: 'string' },
      quick: { type: 'boolean' },
      l1: { type: 'boolean' },
      perf: { type: 'boolean' },
      lite: { type: 'boolean' },
      single: { type: 'boolean' },
      release: { type: 'boolean' },
      stress: { type: 'boolean' },
      case: { type: 'string' },
      'record-baseline': { type: 'boolean' },
      features: { type: 'boolean' },
      advanced: { type: 'boolean' },
      inventory: { type: 'boolean' },
      model: { type: 'string' },
      rebuild: { type: 'boolean' },
      'keep-work': { type: 'boolean' },
      engine: { type: 'string' },
      sm: { type: 'string' },
      help: { type: 'boolean' },
    },
  })
  const usage =
    'node run.mjs --config matrix.json [--inventory | --quick [--lite] | --l1 | --perf | --features | --advanced | --stress [--case concurrency|long|hybrid|combined] | --release | --record-baseline] [--model ID | --engine ID] [--sm N] [--single] [--rebuild] [--keep-work] [--out NEW_DIR] [--baseline report.json --max-drop 10]'
  if (v.help) return console.log(usage)
  check(v.inventory || process.platform === 'linux', 'NVIDIA runner requires Linux')
  check(v.config, usage)
  const cfg = config(await json(v.config))
  const selection = select(cfg, v)
  const limit = Number(v['max-drop'] ?? 10)
  check(limit >= 0 && limit < 100 && (v['max-drop'] === undefined || v.baseline), 'invalid --max-drop')
  const base = v.baseline ? await json(v.baseline) : null
  const full = ['release', 'baseline'].includes(selection.mode)
  if (selection.mode === 'release') {
    validateReference(cfg, base)
    check(base.features.catalog === await digest(cfg.features.catalog), 'model catalog changed, record a new baseline')
  }
  const begin = Date.now()
  const out = resolve(v.out ?? 'runs/' + begin)
  await mkdir(dirname(out), { recursive: true })
  await mkdir(out)
  const work = await mkdtemp(join(out, 'work-'))
  const rows = []
  const report = {
    schema: 'fastllm.acceptance.v1',
    started: new Date(begin).toISOString(),
    status: 'RUNNING',
    runtime: (await readFile(join(cfg.runtime, 'VERSION'), 'utf8')).trim(),
    selection,
    policy: full ? policy : undefined,
    matrix: await digest(v.config),
    externalLibSM: Object.keys(cfg.libraries ?? {}),
    rows,
    errors: [],
  }
  if (v.baseline) report.baseline = { sha256: await digest(v.baseline), limit, started: base?.started }
  function add(kind, props) {
    const row = { kind, ...props, status: 'PENDING' }
    rows.push(row)
    return row
  }
  let writing = Promise.resolve()
  function persist() {
    writing = writing.then(save)
    return writing
  }
  async function save() {
    report.elapsedMs = Date.now() - begin
    if (report.features) report.features.matrix = summarize(report.features, rows)
    for (const [file, body] of [
      ['report.json', JSON.stringify(report, null, 2) + '\n'],
      ['report.html', html(report)],
    ]) {
      const path = join(out, file)
      await writeFile(path + '.tmp', body)
      await rename(path + '.tmp', path)
    }
  }
  const fail = (r, e) => {
    r.status = r.blocked ? 'BLOCKED' : 'FAIL'
    r.error = e.message
    console.error(r.status, ...[r.model, r.name ?? r.engine].filter(Boolean), r.sm ?? r.freeMiB, e.message)
  }
  async function test(r, fn) {
    const t = Date.now()
    try {
      r.data = await fn()
      r.status = 'PASS'
      // Instruction and baseline checks can still reject a completed measurement.
      console.log(
        r.kind === 'perf' ? 'MEASURED' : 'PASS',
        r.kind,
        ...(r.model ? [r.model] : []),
        r.name ?? r.engine,
        r.sm ?? r.freeMiB ?? '',
      )
    } catch (e) {
      fail(r, e)
    }
    r.ms = Date.now() - t
  }
  console.log(out)
  await persist()
  try {
    if (v.perf || full) {
      await perf(cfg, report, work, add, test, persist)
      if (full) {
        report.micro = { prepareMs: report.prepareMs, gpuMs: report.gpuMs, compilation: report.compilation }
        report.released = false
        checkPerfMatrix(cfg, rows)
        if (base) comparePerf(microView(report), microView(base), limit)
        check(rows.every(t => t.status === 'PASS'), 'microbenchmark regression, skipping model loads')
        await persist()
      } else if (v.baseline && rows.every((r) => r.status === 'PASS')) comparePerf(report, base, limit)
    }
    if (!v.perf) {
      await schedule(cfg, report, out, work, add, test, persist)
      if (v.baseline) compare(report, base, limit)
    }
    signal.throwIfAborted()
    if (!v['keep-work'] && rows.length && rows.every((r) => r.status === 'PASS') && !report.errors.length)
      await rm(work, { recursive: true })
  } catch (e) {
    console.error(e.message)
    report.errors.push(e.message)
  }
  report.status =
    rows.length && rows.every((r) => r.status === 'PASS') && !report.errors.length ? 'PASS' : 'FAIL'
  await persist()
  console.log(
    report.status,
    rows.filter((r) => r.status === 'PASS').length + '/' + rows.length,
    (report.elapsedMs / 1000).toFixed(1) + ' s',
  )
  if (report.status !== 'PASS') process.exitCode = 1
}
trapSignals()
main().catch((e) => {
  console.error(e.message)
  process.exitCode = 2
})
