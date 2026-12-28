import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { config } from '../src/config.mjs'
import { harness } from '../src/gpu.mjs'
import { inspectReport, hyPlans } from '../src/images.mjs'
import { measure, verifyPlan } from '../src/hub.mjs'
import { compare } from '../src/baseline.mjs'
import { html } from '../src/report.mjs'
import { schedule } from '../src/schedule.mjs'

test('quick mode schedules image checks without loading the feature catalog', async () => {
  const report = { selection: { mode: 'quick' }, rows: [] }
  const cfg = {
    engines: [{ id: 'fastq4', targets: [120] }],
    compute: [], paths: [], pressure: [], jobs: 1,
  }
  const add = (kind, data) => {
    const row = { kind, ...data }
    report.rows.push(row)
    return row
  }
  const checks = []
  await schedule(cfg, report, '.', '.', add, async (row) => checks.push(row.kind), async () => {})
  assert.deepEqual(checks, ['image'])
  assert.equal(report.rows[0].engine, 'fastq4')
})

test('Hy4.1 requires hybrid DFly evidence and specific rejection reasons', async () => {
  const simulate = async (r) => {
    if (r.sm === 999) throw Error('hy exit 1 GPU architecture mismatch')
    if (r.concurrency === 2) throw Error('hy exit 1 DFly requires one sequence without PP')
    return {
      schema: 1,
      engine: 'fasthy4flash',
      plans: [{ ...r, mode: 'hybrid', estimate_mib: { peak: 45000, host: 60000 } }],
    }
  }
  assert.equal(Object.keys(await hyPlans(simulate, 120)).length, 3)
  await assert.rejects(
    hyPlans((r) => simulate({ ...r, sm: 120 }), 120),
    /wrong_sm/,
  )
  await assert.rejects(
    hyPlans((r) => simulate({ ...r, draft_tokens: 0 }), 120),
    /invalid Hy/,
  )
})

test('matrix is explicit and unambiguous', () => {
  const sample = JSON.parse(readFileSync(new URL('../matrix.example.json', import.meta.url)))
  assert.deepEqual(config(sample).engines.find((e) => e.id === 'fasthy4flash').targets, [120])
  assert.equal(config(sample).engines.length, 5)
  assert.throws(() => config({ ...sample, gpu: null }))
  assert.throws(() => config({ ...sample, compute: [], pressure: [], gpu: -1 }))
  assert.throws(() => config({ ...sample, compute: [75, 75] }))
  assert.throws(() => config({ ...sample, pressure: [sample.pressure[0], sample.pressure[0]] }))
  assert.throws(() => config({ ...sample, target: [70] }))
  assert.throws(() => config({ ...sample, engines: [], compute: [], pressure: [] }))
})

test('virtual target keeps physical device guard and rejects source drift', () => {
  const src = 'const int sm = props.major*10 + props.minor;\nif (sm != FLRT_TEST_SM) return 77;'
  assert.ok(harness(src, 120, 120).endsWith(src))
  assert.match(harness(src, 75, 120), /!= 120\) return 77;\s+const int sm = FLRT_TEST_SM/)
  for (const bad of ['', src + src]) assert.throws(() => harness(bad, 75, 120))
  assert.throws(() => harness(src, 120, 89))
})

test('CLI support needs an explicit rejection test', () => {
  const hash = '1'.repeat(64)
  const pass = { status: 'PASS' }
  const r = {
    schema: 1,
    level: 'simulate',
    engine: 'fastdsv41',
    sm: 75,
    result: 'PASS',
    description: { engine: 'fastdsv41', sm: 120 },
    checks: { image: pass, contract: pass, 'image.gguf': pass, 'sim.cli_only': pass },
    image_sha256: hash,
    exe_sha256: hash,
    manifest: hash,
  }
  assert.equal(inspectReport(r, r.engine, 75, true).cli, true)
  assert.throws(() => inspectReport(r, r.engine, 86, true))
  delete r.checks['sim.cli_only']
  assert.throws(() => inspectReport(r, r.engine, 75, true))
  r.sm = 120
  r.checks.plan = pass
  r.checks['sim.wrong_sm'] = pass
  assert.throws(() => inspectReport(r, r.engine, 120, true), /dspark/)
})

test('low-memory rejection requires explicit shortage on the selected card', () => {
  const gpu = { sm: 120, index: 2, freeMiB: 16384, totalMiB: 70000 }
  const p = {
    engine: 'fastmuse',
    devices: [2],
    hardware: [{ id: 2, free: 16384, sm: 120 }],
    gpu_mib: 15360,
    plans: [],
    gpu_short_mib: 14000,
  }
  assert.equal(verifyPlan(p, gpu, 'shortage', p.engine).mode, 'shortage')
  for (const diff of [{ gpu_short_mib: 0 }, { gpu_mib: 70000 }, { devices: [1] }])
    assert.throws(() => verifyPlan({ ...p, ...diff }, gpu, 'shortage', p.engine))
})

const capture = {
  schema: 'fastllm.capture.v1',
  engine: { id: 'fastq4', context: 4096, concurrency: 1 },
  rounds: [0, 815, 815, 815].map((cached, i) => ({
    cached,
    prompt: 815,
    done: true,
    finish: 'length',
    tokens: 101,
    first_us: 10000,
    last_us: 10000 + [5000000, 1200000, 900000, 1000000][i],
  })),
}
test('fully cached hot requests are valid, cold and incomplete rounds are guarded', () => {
  const result = measure(capture, 'fastq4')
  assert.equal(result.decode, 100)
  assert.equal(result.ttft, 10)
  assert.equal(result.firstPromptRate, 81500)
  for (const diff of [{ done: false }, { tokens: 1 }, { first_us: 0 }, { cached: 1 }, { cached: 816 }]) {
    const c = structuredClone(capture)
    Object.assign(c.rounds[0], diff)
    assert.throws(() => measure(c, 'fastq4'))
  }
})

const base = {
  schema: 'fastllm.acceptance.v1',
  status: 'PASS',
  released: true,
  errors: [],
  gpu: { sm: 120, name: 'GPU', driver: '580', totalMiB: 70000 },
  rows: [
    {
      kind: 'bench',
      engine: 'fastq4',
      freeMiB: 16384,
      status: 'PASS',
      data: {
        ...measure(capture, 'fastq4'),
        mode: 'hybrid',
        memory: 'strict',
        precision: 'auto',
        options: { context: 4096 },
        launch: { kv: 'fp16' },
        checkpoint: '123',
        answer: '42',
      },
    },
  ],
}
test('different checkpoint, launch, GPU, prompt or incomplete baseline cannot pass', () => {
  for (const edit of [
    (r) => (r.rows[0].data.checkpoint = '456'),
    (r) => (r.rows[0].data.launch.kv = 'fp8'),
    (r) => (r.gpu.sm = 80),
    (r) => r.rows[0].data.rounds[1].cached--,
    (r) => (r.status = 'FAIL'),
    (r) => (r.rows = []),
  ]) {
    const changed = structuredClone(base)
    edit(changed)
    assert.throws(() => compare(structuredClone(base), changed, 10))
  }
})
test('pre-L1 baseline retains every original check and requires added evidence', () => {
  const legacy = structuredClone(base)
  legacy.rows.push({ kind: 'probe', sm: 120, name: 'topk', status: 'PASS' })
  const next = structuredClone(legacy)
  next.selection = { l1: true }
  next.baseline = {}
  next.rows.push(
    { kind: 'unit', engine: 'fastq4', name: 'numeric', status: 'PASS' },
    { kind: 'probe', sm: 120, engine: 'fastq4', name: 'branches', status: 'PASS' },
  )
  compare(next, legacy, 10)
  assert.equal(next.baseline.extendedL1, true)
  const missing = structuredClone(next)
  missing.rows.splice(1, 1)
  assert.throws(() => compare(missing, legacy, 10), /matrix changed/)
  const failed = structuredClone(next)
  failed.rows.at(-1).status = 'FAIL'
  assert.throws(() => compare(failed, legacy, 10), /incomplete L1/)
  const reduced = structuredClone(next)
  reduced.rows.pop()
  assert.throws(() => compare(reduced, next, 10), /matrix changed/)
})
test('decode threshold includes the boundary', () => {
  for (const [decode, want] of [
    [90, 'PASS'],
    [89, 'FAIL'],
  ]) {
    const current = structuredClone(base)
    current.rows[0].data.decode = decode
    compare(current, base, 10)
    assert.equal(current.rows[0].status, want)
  }
})
test('standalone report escapes diagnostic and evidence', () => {
  const out = html({ ...base, errors: ['<img src=x onerror=alert(1)>'] })
  assert.ok(out.includes('&lt;img') && !out.includes('<img'))
})
