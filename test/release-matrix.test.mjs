import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { config } from '../src/config.mjs'
import { select } from '../src/schedule.mjs'
import { compareStress } from '../src/baseline.mjs'
import { burst, checkStress, longInput } from '../src/features/stress.mjs'
import { profiles, core } from '../src/features/catalog.mjs'
import { hybridEvidence } from '../src/hub.mjs'
import { probes } from '../src/gpu.mjs'
import { unitRows } from '../src/l1/suite.mjs'
import { scenarios } from '../src/advanced/run.mjs'
import { parsePerf, suites } from '../src/perf/cases.mjs'
import { checkPerfMatrix, microView, policy, requireCatalog, requireReleaseMatrix, validateReference } from '../src/release.mjs'

const sample = () => config(JSON.parse(readFileSync(new URL('../release.example.json', import.meta.url))))

test('the release floor applies to recording and signing off, never to quick runs', () => {
  const record = { 'record-baseline': true }
  const release = { release: true, baseline: 'old.json' }
  assert.equal(select(sample(), record).mode, 'baseline')
  assert.equal(select(sample(), release).mode, 'release')
  assert.equal(select(sample(), { stress: true }).mode, 'stress')
  for (const name of ['long', 'concurrency', 'hybrid', 'combined']) {
    assert.equal(select(sample(), { stress: true, case: name }).case, name)
    assert.throws(() => select(sample(), { ...release, case: name }))
    assert.throws(() => select(sample(), { ...record, case: name }))
  }
  assert.throws(() => select(sample(), { stress: true, case: 'skip' }))
  assert.throws(() => select(sample(), { release: true }), /baseline/)
  assert.throws(() => validateReference(sample(), { status: 'PASS' }), /reference/)
  for (const flags of [release, record, { stress: true }]) {
    for (const extra of [{ quick: true }, { engine: 'fastq4' }, { perf: true }, { advanced: true }])
      assert.throws(() => select(sample(), { ...flags, ...extra }))
  }
  assert.throws(() => select(sample(), { ...record, ...release }))
  for (const edit of [
    c => c.engines.pop(),
    c => c.engines[0].targets.shift(),
    c => c.compute.shift(),
    c => c.paths.pop(),
    c => c.paths.find(p => p.name === 'gguf-mtp').rules.pop(),
    c => { c.paths.find(p => p.name === 'fp8-mtp').precision = 'w4a8' },
    c => { c.pressure[0].action = 'plan' },
    c => { c.pressure[0].freeMiB++ },
  ]) {
    const c = sample()
    edit(c)
    assert.throws(() => requireReleaseMatrix(c))
    assert.throws(() => select(structuredClone(c), release))
    assert.throws(() => select(structuredClone(c), record))
    assert.equal(select(c, { quick: true }).mode, 'quick')
    assert.deepEqual([c.paths.length, c.pressure.length], [0, 0])
  }
})

function catalog() {
  const quant = ['NVFP4', 'FP8', 'FP8 Block', 'MXFP4 / FP8', 'FP4 / FP8', 'INT4']
  return ['fastq4', 'fastq4-fp8', 'fastmuse', 'fastnano', 'fastdsv41', 'fasthy4flash'].map((id, i) => ({
    id, quant: quant[i], engine: id.split('-')[0], revision: 'v1', targets: [120],
    required: id === 'fasthy4flash' ? [...core, 'vision'] : core,
  }))
}

test('required model IDs cannot be reused with another engine or precision', () => {
  const models = catalog()
  requireCatalog({ models })
  const partial = structuredClone(models)
  partial[5].required.pop()
  assert.throws(() => requireCatalog({ models: partial }), /model checks/)
  assert.throws(() => requireCatalog({ models: models.slice(1) }))
  models[1].quant = 'NVFP4'
  assert.throws(() => requireCatalog({ models }), /fastq4-fp8/)
})

function microRows(c) {
  return c.engines.flatMap(e => e.targets.map(sm => ({
    kind: 'perf', engine: e.id, sm, status: 'PASS',
    data: { cases: suites(e.id).map(s => ({ id: s.id, issues: [], level: 3, expected: 3, us: 1 })) },
  })))
}

test('all SM and micro inputs are mandatory, including four native HY4 graphs', () => {
  const c = sample()
  const rows = microRows(c)
  const view = microView({ rows: [...rows, { kind: 'bench' }] })
  assert.equal(view.rows.length, 21)
  assert.equal(view.rows.flatMap(r => r.data.cases).length, 199)
  checkPerfMatrix(c, view.rows)
  assert.throws(() => checkPerfMatrix(c, rows.slice(1)))
  assert.throws(() => checkPerfMatrix(c, rows.concat(rows[0])))
  const hy = rows.find(r => r.engine === 'fasthy4flash')
  const lines = suites(hy.engine).map(s =>
    'QA_PERF ' + s.id + ' 120 16 1 0 0 120/120/' + s.smRule(120).kernels[0] + ' 1'.repeat(11))
  const fixture = lines.join('\n') + '\nQA_DONE'
  hy.data.cases = parsePerf(fixture, hy.engine, 120, 120)
  assert.deepEqual(hy.data.cases.map(c => c.level), [3, 3, 3, 3])
  checkPerfMatrix(c, rows)
  hy.data.cases = parsePerf(fixture.replace('topRoutes', 'topRoutes,120/120/extra'), hy.engine, 120, 120)
  assert.throws(() => checkPerfMatrix(c, rows), /fusion/)
  hy.data.cases.pop()
  assert.throws(() => checkPerfMatrix(c, rows), /fusion/)
})

const requests = n => ({ active: 0, started: n, succeeded: n, rejected: 0, failed: 0 })
function fixture() {
  const load = name => ({ plan: { ...profiles[name], mode: 'gpu', parallel: 'single', prefix_cache: false } })
  return {
    status: 'PASS', gpu: 0,
    data: {
      identity: { revision: 'v1' }, released: true, stressLoad: load('stress'), longLoad: load('long'),
      bursts: [8, 32].map((n, i) => {
        const total = i ? 40 : 8
        return {
          concurrency: n, peak: n, ms: 100, tokens: n * 32,
          stats: {
            requests: requests(total), tokens: { output: total * 32 },
            speculative: { method: 'mtp', proposed: total * 30, accepted: total * 15 },
            graph: { batch_replays: total },
          },
        }
      }),
      long: [8192, 32768].map(size => ({ size, input: size, output: 4, ms: 100, graphRows: size, retrieved: true })),
      metrics: { requests: requests(2), tokens: { cached: 0, input: 40960, output: 8 }, graph: { prefill_rows: 40960 } },
    },
  }
}

test('stress proof needs simultaneous requests, per-burst counters, cold long inputs and cooldown', () => {
  checkStress(fixture().data)
  const longOnly = fixture().data
  delete longOnly.bursts
  delete longOnly.stressLoad
  checkStress(longOnly, 'long')
  assert.throws(() => checkStress(longOnly))
  const concurrentOnly = fixture().data
  delete concurrentOnly.longLoad
  delete concurrentOnly.long
  checkStress(concurrentOnly, 'concurrency')
  assert.throws(() => checkStress(concurrentOnly))
  for (const edit of [
    d => d.bursts[1].peak--,
    d => d.bursts[1].stats.requests.succeeded--,
    d => d.bursts[1].stats.tokens.output--,
    d => { d.bursts[1].stats.speculative = d.bursts[0].stats.speculative },
    d => { d.bursts[1].stats.graph = d.bursts[0].stats.graph },
    d => { d.stressLoad.plan.memory = 'pooled' },
    d => { d.longLoad.plan.mode = 'hybrid' },
    d => { d.longLoad.plan.memory = 'pooled' },
    d => { d.long[1].graphRows = 8192 },
    d => { d.long[0].graphRows++ },
    d => { d.metrics.graph.prefill_rows-- },
    d => { d.long[1].retrieved = false },
    d => d.metrics.tokens.cached++,
    d => d.long.pop(),
    d => { d.released = false },
  ]) {
    const { data } = fixture()
    edit(data)
    assert.throws(() => checkStress(data))
  }
})

test('combined stress subtracts the two prior bursts before checking long input graphs', () => {
  const { data } = fixture()
  data.combinedLoad = { plan: { ...profiles.combined, mode: 'gpu', parallel: 'single', prefix_cache: false } }
  delete data.longLoad
  delete data.stressLoad
  const prior = data.bursts[1].stats
  prior.graph.prefill_rows = 1720
  prior.tokens.input = 1720
  data.metrics.requests = requests(42)
  data.metrics.tokens.input += prior.tokens.input
  data.metrics.tokens.output += prior.tokens.output
  data.metrics.graph.prefill_rows += prior.graph.prefill_rows
  checkStress(data, 'combined')
  assert.throws(() => checkStress(data))
  data.metrics.graph.prefill_rows = 40960
  assert.throws(() => checkStress(data, 'combined'), /graph counters/)
})

test('short concurrent calls reject crossed replies, long calls reject truncation or cache hits', async () => {
  const signal = AbortSignal.timeout(1000)
  const api = { call: async () => ({ active: 8 }), chat: async () => ({ text: '101 '.repeat(20), output: 60 }) }
  await assert.rejects(burst(api, 8, signal), /crossed/)
  const ok = { input: 32823, cached: 0, finish: 'stop', text: '5493', output: 4 }
  for (const change of [{ input: 8192 }, { cached: 3 }, { text: '8217' }, { finish: 'length' }]) {
    api.chat = async () => ({ ...ok, ...change })
    await assert.rejects(longInput(api, 32768, signal))
  }
  api.chat = async () => ok
  assert.equal((await longInput(api, 32768, signal)).retrieved, true)
})

test('stress compares like workloads and gates each rate independently', () => {
  for (const group of ['bursts', 'long']) {
    const current = fixture()
    current.data[group][1].ms = 120
    compareStress(current, fixture(), 10)
    assert.equal(current.status, 'FAIL')
    assert.equal(current.data[group][0].change, 0)
  }
  const changed = fixture()
  changed.data.longLoad.plan.chunk = 256
  assert.throws(() => compareStress(changed, fixture(), 10), /different stress plan/)
})

test('a hybrid plan alone cannot establish expert placement under a memory cap', () => {
  const line = 'fastq4 auto device=mapped-host free=16045 target=14849 fixed=6342 table=19532 experts=18816 kv=168'
  assert.equal(hybridEvidence(line, 15360).expertsMiB, 18816)
  for (const text of ['', line.replace('mapped-host', 'gpu'), line.replace('18816', '0')])
    assert.throws(() => hybridEvidence(text, 15360))
  assert.throws(() => hybridEvidence(line, 14000))
})

test('a reference must retain every stage, model, signed executable, pressure and upgrade check', () => {
  const c = sample()
  const models = catalog()
  const rows = microRows(c)
  const add = (kind, fields, data = {}) => rows.push({ kind, status: 'PASS', ...fields, data })
  unitRows(c, add)
  for (const sm of c.compute) for (const name of Object.keys(probes)) add('probe', { sm, name })
  for (const e of c.engines) for (const sm of e.targets) {
    const cli = e.id === 'fastdsv41' && sm < 120
    const image = { engine: e.id, sm }
    add('image', image, { cli, exe: 'hash' })
    if (!cli) add('package', image, { exe: 'hash' })
    if (e.id === 'fastq4') add('probe', { ...image, name: 'branches' })
  }
  for (const p of c.paths) add('paths', { engine: p.id, name: p.name }, { rules: p.rules })
  for (const { id: engine, freeMiB, expect, action } of c.pressure)
    add(action, { engine, freeMiB, expect }, {
      mode: expect, answer: '42', firstPromptRate: 1, decode: 1, budgetMiB: freeMiB - 1024,
      placement: { device: 'mapped-host', expertsMiB: 18000, targetMiB: 14849 },
      upgrade: engine === c.packages.upgrade && action === 'bench'
        ? { previous: '1', current: '2', rollback: '1', healthy: true } : undefined,
    })
  add('stress', { model: 'fastq4', engine: 'fastq4', sm: 120 }, fixture().data)
  const passed = keys => Object.fromEntries(keys.map(k => [k, { status: 'PASS' }]))
  for (const m of models) {
    const info = { engine: m.engine, sm: 120 }
    const identity = { revision: m.revision, engram: { sha256: 'file' } }
    const checks = passed(m.required)
    checks.identity.revision = m.revision
    add('feature', { ...info, name: m.id }, { checks })
    for (const { name, required } of scenarios(m.engine)) {
      const checks = passed(required)
      if (checks.tp) Object.assign(checks.tp, { rankMiB: [2048, 2048], smPercent: [1, 1] })
      add('advanced', { ...info, model: m.id, name }, {
        checks, identity, comparison: { equal: true }, auto: { digest: 'a' }, fixed: { digest: 'a' },
        control: { equal: true, digests: ['a', 'a', 'a'] },
      })
    }
  }
  const base = {
    schema: 'fastllm.acceptance.v1', policy, selection: { mode: 'baseline' }, status: 'PASS',
    released: true, errors: [], catalog: { sha256: 'signed' }, gpu: { sm: 120 },
    features: { catalog: 'models', models }, rows,
  }
  validateReference(c, base)
  for (const kind of new Set(rows.map(r => r.kind))) {
    const removed = rows.find(r => r.kind === kind)
    assert.throws(() => validateReference(c, { ...base, rows: rows.filter(r => r !== removed) }), kind)
  }
  const pkg = rows.find(r => r.kind === 'package')
  pkg.data.exe = 'changed'
  assert.throws(() => validateReference(c, base), /package and image/)
  pkg.data.exe = 'hash'
  rows.find(r => r.data.upgrade).data.upgrade.rollback = '2'
  assert.throws(() => validateReference(c, base), /rollback/)
})
