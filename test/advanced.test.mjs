import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { config } from '../src/config.mjs'
import { select } from '../src/schedule.mjs'
import { summarize } from '../src/features/matrix.mjs'
import { html } from '../src/report.mjs'
import { argumentsFor, scenarios, validateResults, checkAdvanced, offlineRequests } from '../src/advanced/run.mjs'
import {
  fullReplay,
  loan,
  plainControl,
  exchange,
  residency,
  switching,
  verification,
  tensorParallel,
  offlinePenalties,
} from '../src/advanced/evidence.mjs'

const raw = () => JSON.parse(readFileSync(new URL('../release.example.json', import.meta.url)))
const model = {
  id: 'fastnano',
  name: 'Nano',
  engine: 'fastnano',
  quant: 'MXFP4',
  revision: 'a'.repeat(40),
  required: ['identity', 'start'],
  declared: {},
  sm: [86, 120],
  targets: [86, 120],
}
const ids = Array.from({ length: 96 }, (_, i) => i)
const result = (fields) => 'RESULT ' + JSON.stringify({ in: 51, out: 96, ids, text: 'story', ...fields })
test('DSV41 rejects invalid JSONL before the one matching DSpark verification prompt', () => {
  const auto = argumentsFor('fastdsv41', 'auto')
  const fixed = argumentsFor('fastdsv41', 'fixed')
  assert.ok(!auto.includes('--prompt') && !auto.includes('--suite'))
  assert.ok(scenarios('fastdsv41')[0].required.includes('offlinePenalties'))
  const rows = offlineRequests().trim().split('\n').map(JSON.parse)
  assert.equal(rows.length, 4)
  assert.equal(rows[0].frequency_penalty, 0.5)
  assert.equal(rows.at(-1).prompt, fixed[fixed.indexOf('--prompt') + 1])
  const valid = result({ name: 'verification' })
  const errors = 'ERROR unsupported additive frequency_penalty\nERROR unsupported additive presence_penalty\nERROR invalid repetition_penalty\n'
  assert.deepEqual(offlinePenalties(valid, errors), { accepted: 1, rejected: 3 })
  assert.throws(() => offlinePenalties(valid, errors.replace('frequency_penalty', 'unknown option')))
  assert.throws(() => offlinePenalties(valid + '\n' + valid, errors))
  assert.throws(() => offlinePenalties(result({ name: 'other' }), errors))
})
const column = 93585408
function paths(bins) {
  const n = bins.reduce((s, v) => s + v, 0)
  const rows = Object.fromEntries(
    bins.map((replays, i) => [i + 2, { replays, unreplayed: 0 }]).filter(([, v]) => v.replays),
  )
  return (
    'FLRT_PATHS ' +
    JSON.stringify({
      schema: 1,
      graph: { eligible: n, replays: n, unreplayed: 0, recapture: 0, rows },
      kv: { borrow_bytes: 2 * column, return_bytes: column },
    })
  )
}
const nano = (bins, accepted, proposed) => ({
  stdout: 'same\n',
  stderr: [
    'model 1.2s device 0 experts 271..272 GPU 30.94 GiB CPU 23.94 GiB',
    'warm 0.291s ready (sealed)',
    paths(bins),
    'MTP accepted ' + accepted + '/' + proposed,
    'input 41 output 96 first 162.9ms decode 169.86 tok/s',
  ].join('\n'),
})
function measurements() {
  const rows = scenarios('fastnano').map(({ name, required }) => ({
    kind: 'advanced',
    status: 'PASS',
    name,
    model: model.id,
    engine: model.engine,
    sm: 120,
    rules: required,
    data: { checks: {}, identity: { revision: model.revision } },
  }))
  validateResults(
    'fastnano',
    'verify',
    { auto: nano([7, 20, 13], 51, 86), fixed: nano([1, 1, 34], 58, 105) },
    rows[0].data,
  )
  validateResults(
    'fastnano',
    'tp2',
    {
      tp2: {
        stdout: '<think>19 + 23</think>42',
        stderr: '',
        sample: { rankMiB: [32904, 24160], smPercent: [44, 29] },
      },
    },
    rows[1].data,
  )
  return rows
}

test('P2 cannot narrow release coverage or duplicate the primary GPU', () => {
  const cfg = config(raw())
  assert.equal(select(cfg, { advanced: true, engine: 'fastnano', single: true }).mode, 'advanced')
  for (const v of [
    { sm: '75' },
    { features: true },
    { release: true },
    { quick: true },
    { engine: 'missing' },
    { baseline: 'old' },
  ])
    assert.throws(() => select(cfg, { advanced: true, ...v }))
  assert.throws(() => select(cfg, { release: true, single: true }))
  const bad = raw()
  bad.features.peer = bad.gpu
  assert.throws(() => config(bad), /peer/)
  delete bad.features.peer
  assert.throws(() => select(config(bad), { release: true }), /peer/)
  for (const { id } of cfg.engines) {
    assert.equal(scenarios(id, true).length, 1)
    assert.deepEqual(
      scenarios(id).map((c) => c.name),
      ['verify', 'tp2'],
    )
    const args = argumentsFor(id, 'tp2')
    assert.ok(args.includes('--tp'))
    assert.equal(args[args.indexOf('--tp') + 1], ['fastmuse', 'fastnano'].includes(id) ? '1' : '2')
    assert.notDeepEqual(argumentsFor(id, 'auto'), argumentsFor(id, 'fixed'))
  }
})

test('one PID must reside on both devices at once and answer correctly', () => {
  const parse = (csv) => residency('# gpu pid type sm mem fb command\n' + csv, 21, [4, 5])
  const both = parse('5 21 C 30 0 2000 engine\n4 21 C 40 0 3000 engine\n0 21 C 41 0 9999 other')
  assert.deepEqual(both, { rankMiB: [3000, 2000], smPercent: [40, 30] })
  const q4 = '[Qwen4 TP] 2 ranks ready\nfastq4 run=1 batch=1 input=3 output=4 ttft_ms=1'
  const tp = (s, reply = '42', stderr = q4) => tensorParallel('fastq4', reply, stderr, s)
  assert.equal(tp(both).answer, '42')
  for (const x of [
    parse('4 21 C 20 0 3000\n5 42 C 20 0 2000'),
    parse('5 21 C 30 1 2000'),
    { ...both, smPercent: [40, 0] },
    { ...both, rankMiB: [3000, 90] },
  ])
    assert.throws(() => tp(x))
  assert.throws(() => tp(both, '142'))
  assert.throws(() => tp(both, '42', 'fallback'))
  assert.throws(() => parse('4 21 C 30 0 N/A'))
})

test('verification rejects fallback, recapture, empty paths and tail-only width changes', () => {
  const { auto, fixed, checks } = measurements()[0].data
  assert.equal(checks.graph.auto.eligible, 40)
  assert.deepEqual(checks.draft.histogram, { 1: 7, 2: 20, 3: 13 })
  for (const g of [{ replays: 39, unreplayed: 1 }, { recapture: 1 }, { eligible: 0, replays: 0 }])
    assert.throws(() => fullReplay({ graph: { ...auto.graph, ...g } }))
  assert.throws(() => switching(fixed, fixed))
  assert.throws(() => switching(auto, auto))
  const broken = nano([7, 20, 13], 51, 87)
  assert.throws(() => verification('fastnano', broken.stdout, broken.stderr, false), /proposal/)
  const data = { checks: {} }
  validateResults(
    'fastnano',
    'verify',
    { auto: nano([1, 1, 34], 58, 105), fixed: nano([1, 1, 34], 58, 105) },
    data,
  )
  assert.equal(data.checks.draft.status, 'FAIL')
  assert.equal(data.checks.graph.status, 'PASS')
})

test('Q4 verifies the strict guard and keeps output drift separate from graph coverage', () => {
  const q4 = (fixed) => ({
    stdout: ids.map((n) => (fixed && n === 19 ? 99 : n)).join(' '),
    stderr: [
      'fastq4 sealed=1 denied=0 strict=1',
      fixed ? paths([0, 0, 48]) : paths([2, 5, 36]),
      fixed
        ? 'fastq4 MTP rounds=48 proposed=144 accepted=47 threshold=0.000 batched=0'
        : 'fastq4 MTP rounds=47 proposed=120 accepted=47 threshold=0.250 batched=0',
      'fastq4 run=1 batch=1 input=51 cached=0 output=96 fetches=49',
    ].join('\n'),
  })
  const data = { checks: {} }
  validateResults('fastq4', 'verify', { auto: q4(false), fixed: q4(true) }, data)
  assert.equal(data.checks.draft.status, 'PASS')
  assert.equal(data.checks.graph.status, 'PASS')
  assert.equal(data.comparison.firstDifference, 20)
  assert.deepEqual(data.comparison.ids, [19, 99])
  const a = q4(false)
  assert.throws(() => verification('fastq4', a.stdout, a.stderr.replace('denied=0', 'denied=1'), false))
  assert.throws(() => verification('fastq4', a.stdout, a.stderr, true))
})

test('FastQ4 ordinary repeats detect drift without guessing at the cause or accepting cached runs', () => {
  const args = argumentsFor('fastq4', 'plain')
  assert.equal(args[args.indexOf('--runs') + 1], '3')
  assert.ok(!args.includes('--mtp') && !args.includes('--draft-min-p'))
  const same = ids.join(' ')
  const log = {
    stderr: [
      'fastq4 sealed=1 denied=0 strict=1',
      paths([]),
      ...[1, 2, 3].map((i) => 'fastq4 run=' + i + ' batch=1 input=51 cached=0 output=96 fetches=96'),
    ].join('\n'),
    stdout: [same, same, same].join('\n'),
  }
  const stable = plainControl(log)
  assert.equal(stable.equal, true)
  for (const stderr of [
    log.stderr.replace('cached=0', 'cached=1'),
    log.stderr.replace('run=3', 'run=2'),
    log.stderr.replace('fetches=96', 'fetches=48'),
    log.stderr.replace(paths([]), paths([2])),
  ])
    assert.throws(() => plainControl({ ...log, stderr }))
  assert.throws(() => plainControl({ ...log, stdout: same }))
  const diff = plainControl({ ...log, stdout: [same, same, same.replace(' 11 ', ' 222 ')].join('\n') })
  assert.equal(diff.firstDifference, 12)
  assert.deepEqual(diff.ids, [11, 11, 222])
  const rows = measurements()
  const q = { ...model, engine: 'fastq4', id: 'fastq4' }
  for (const r of rows) r.model = r.engine = q.engine
  const gate = () => checkAdvanced([q], rows, 120)
  for (const c of [
    undefined,
    diff,
    { ...diff, equal: true },
    { ...stable, digests: stable.digests.slice(1) },
  ]) {
    rows[0].data.control = c
    assert.throws(gate, /普通解码/)
  }
  rows[0].data.control = stable
  gate()
})

test('Muse stresses the Hub-supported seven-candidate cap with identical inputs and FP8 KV', () => {
  const args = argumentsFor('fastmuse', 'auto', 'draft')
  assert.equal(args[args.indexOf('--kv-cache-dtype') + 1], 'fp8')
  assert.ok(args.includes('--chat') && args.includes('auto:7'))
  assert.deepEqual(
    args.map((x) => (x === 'auto:7' ? '7' : x)),
    argumentsFor('fastmuse', 'fixed', 'draft'),
  )
})

test('KV must cross the configured boundary and return at least one full column', () => {
  const { auto, checks } = measurements()[0].data
  assert.equal(checks.loan.boundary, 80)
  assert.equal(checks.loan.returnBytes, column)
  for (const kv of [
    { borrow_bytes: column },
    { return_bytes: 0 },
    { return_bytes: 1 },
    { borrow_bytes: 0, return_bytes: column },
  ])
    assert.throws(() => loan({ ...auto, kv }))
  for (const window of [{ input: 81 }, { output: 30 }, { limit: 271 }])
    assert.throws(() => loan({ ...auto, window: { ...auto.window, ...window } }))
})

test('HY uses post-warmup CUDA launches and validates independent CLI counters', () => {
  const trace = { errors: 0, recapture: 0, launches: [52, 41, 23, 7, 2] }
  const exec = (patch = {}) =>
    verification(
      'fasthy4flash',
      result({ verify_graphs: 4, rounds: 73, verify: 32, draft: 43, accepted: 22 }),
      'QA_HY_GRAPHS ' + JSON.stringify({ ...trace, ...patch }),
      false,
    ).stats
  assert.deepEqual(exec().histogram, { 1: 23, 2: 7, 3: 2 })
  for (const launches of [[], [52, 41, 23, 7, 1], [52, 41, 22, 8, 2], [52, 40, 23, 7, 2]])
    assert.throws(() => exec({ launches }))
  assert.throws(() => exec({ errors: 1 }))
  assert.throws(() => fullReplay(exec({ recapture: 1 })))
})

test('expert residency and cache hits alone are insufficient replacement evidence', () => {
  const hy = (exchanged) =>
    exchange('fasthy4flash', result({ in: 256, expert_hits: 80, expert_lookups: 100, exchanged }))
  assert.equal(hy(12).replacements, 12)
  for (const x of [0, 21, undefined]) assert.throws(() => hy(x))
  const ds = (n) =>
    exchange(
      'fastdsv41',
      '',
      '[Fastllm] Block32 exchange cuda:0: 20 exclusive slots, ' + n + ' replacements.',
    )
  assert.throws(() => ds(0))
  assert.equal(ds(2).replacements, 2)
})

test('Muse bins include genuine no-draft rounds and DSpark must match actual verifier launches', () => {
  const logs =
    paths([0, 0, 7, 0, 0, 0, 12]) +
    '\nbatch=1 tokens=96 rounds=23 accepted=72/105 ttft_ms=1\n' +
    'adaptive_draft replays=23/23 candidates 0=4 3=7 7=12'
  const muse = (log) => verification('fastmuse', ids.join(' '), log, false).stats
  assert.deepEqual(muse(logs).window.candidates, { 0: 4, 3: 7, 7: 12 })
  assert.throws(() => muse(logs.replace('3=7 7=12', '3=8 7=11')))
  assert.throws(() => muse(logs.replace('23/23', '0/23')))
  const ds = (n) =>
    verification(
      'fastdsv41',
      result({ verify_graphs: n, verify: 30, rounds: 32, draft: 95, accepted: 63 }),
      paths([10, 5, 0, 0, 15]),
      false,
    ).stats
  assert.equal(ds(30).slots, 5)
  assert.throws(() => ds(29))
  const log = JSON.parse(paths([45, 4, 1, 3]).slice('FLRT_PATHS '.length))
  log.graph.rows[1] = { replays: 1, unreplayed: 0 }
  log.graph.replays++
  log.graph.eligible++
  const anchored = (patch = {}) =>
    verification(
      'fastdsv41',
      result({ verify: 53, verify_graphs: 54, rounds: 54, draft: 68, accepted: 41, ...patch }),
      'FLRT_PATHS ' + JSON.stringify(log),
      false,
    ).stats
  assert.equal(fullReplay(anchored()).eligible, 53)
  assert.equal(anchored().graph.anchor.replays, 1)
  assert.equal(anchored({ accepted: 43 }).window.pending, 2)
  for (const invalid of [
    { verify: 54 },
    { verify_graphs: 53 },
    { rounds: 53 },
    { draft: 69 },
    { accepted: 40 },
    { accepted: 47 },
  ])
    assert.throws(() => anchored(invalid))
  log.graph.rows[1] = { replays: 0, unreplayed: 1 }
  log.graph.replays--
  log.graph.unreplayed++
  assert.throws(() => fullReplay(anchored({ verify_graphs: 53 })))
})

test('release rejects absent, duplicate, stale, wrong-SM or divergent P2 evidence', () => {
  const rows = measurements()
  const gate = (rows) => checkAdvanced([model], rows, 120)
  gate(rows)
  assert.throws(() => gate(rows.slice(0, 1)))
  assert.throws(() => gate([...rows, rows[1]]))
  const old = structuredClone(rows)
  delete old[1].data.checks.tp.smPercent
  assert.throws(() => gate(old))
  for (const change of [
    (r) => (r.sm = 86),
    (r) => (r.status = 'BLOCKED'),
    (r) => (r.data.identity.revision = 'old'),
    (r) => delete r.data.checks.loan,
    (r) => (r.data.fixed.digest = 'other'),
    (r) => (r.data.comparison.equal = false),
  ]) {
    const copy = structuredClone(rows)
    change(copy[0])
    assert.throws(() => gate(copy))
  }
})

test('report separates P2 path evidence, P1 checks, other architectures and output review', () => {
  const rows = measurements()
  const features = { models: [model], drafts: [], plugins: [] }
  const matrix = summarize(features, rows)
  assert.equal(matrix[0].checks.graph, 'UNTESTED')
  assert.equal(matrix[1].checks.graph, 'PASS')
  assert.equal(matrix[1].checks.start, 'UNTESTED')
  rows[0].data.comparison = { equal: false, firstDifference: 2, unit: 'character' }
  const page = html({
    features,
    rows,
    selection: { mode: 'advanced' },
    status: 'PASS',
    errors: [],
    elapsedMs: 1,
  })
  for (const s of [
    '76 / 76',
    '178.5 MiB',
    '首次分歧 · 第 2 个字符',
    '路径通过，输出待复核',
    '32904 / 24160 MiB',
  ])
    assert.ok(page.includes(s), s)
  rows[0].data.identity.revision = 'old'
  assert.equal(summarize(features, rows)[1].checks.graph, 'STALE')
})
