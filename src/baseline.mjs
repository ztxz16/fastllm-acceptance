import { isDeepStrictEqual } from 'node:util'
import { check } from './process.mjs'
import { checkStress } from './features/stress.mjs'

function speed(row, label, value, ref, limit) {
  check([value, ref].every(n => Number.isFinite(n) && n > 0), 'invalid ' + label + ' measurement')
  const change = 100 * (value / ref - 1)
  if (value < ref * (1 - limit / 100)) {
    row.status = 'FAIL'
    row.error = [row.error, label + ' 下降 ' + (-change).toFixed(1) + '%，允许 ' + limit + '%'].filter(Boolean).join(' · ')
  }
  return change
}

export function compareStress(row, ref, limit) {
  const a = row.data, b = ref?.data
  checkStress(a)
  checkStress(b)
  check(a.identity.revision === b.identity.revision && row.gpu === ref.gpu, 'different stress model or GPU')
  for (const key of ['stressLoad', 'longLoad']) {
    const actual = a[key].plan, expected = b[key].plan
    for (const k of ['mode', 'memory', 'precision', 'kv', 'context', 'chunk', 'concurrency', 'speculative', 'threshold', 'draft_tokens'])
      check(actual[k] === expected[k], 'different stress plan: ' + k)
  }
  for (const [i, v] of a.bursts.entries()) {
    const old = b.bursts[i]
    check(v.tokens === old.tokens, 'different concurrent output lengths')
    v.change = speed(row, v.peak + ' 路吞吐', v.tokens / v.ms, old.tokens / old.ms, limit)
  }
  for (const [i, v] of a.long.entries()) {
    const old = b.long[i]
    check(v.input === old.input && v.output === old.output, 'different long-context workload')
    v.change = speed(row, v.size / 1024 + 'K 端到端输入速率', v.input / v.ms, old.input / old.ms, limit)
  }
}

export function compare(current, base, limit) {
  check(
    base?.schema === 'fastllm.acceptance.v1' &&
      base.status === 'PASS' &&
      base.released === true &&
      base.rows.every((r) => r.status === 'PASS'),
    'baseline must be a completed successful run',
  )
  const benches = (r) => r.rows.filter((row) => row.kind === 'bench')
  const coverage = (r) =>
    r.rows
      .map((t) =>
        JSON.stringify([
          t.kind,
          t.engine,
          t.sm ?? (['bench', 'plan'].includes(t.kind) ? r.gpu?.sm : undefined),
          t.name,
          t.model,
          t.simulate,
          t.freeMiB,
          t.expect,
          t.rules,
        ]),
      )
      .sort()
  // Upgrade a pre-L1 report once. Keep every original check, including the
  // exact set of probes and workload dimensions, in the comparison.
  const added = (t) =>
    t.kind === 'unit' || (t.kind === 'probe' && t.name === 'branches' && t.engine === 'fastq4')
  let comparable = current
  if (current.selection?.l1 && base.selection?.l1 === undefined && !base.rows.some(added)) {
    const extra = current.rows.filter(added)
    check(
      extra.some((t) => t.kind === 'unit') && extra.every((t) => t.status === 'PASS'),
      'incomplete L1 evidence',
    )
    comparable = { ...current, rows: current.rows.filter((t) => !added(t)) }
    if (current.baseline) current.baseline.extendedL1 = true
  }
  check(isDeepStrictEqual(coverage(comparable), coverage(base)), 'acceptance matrix changed')
  for (const row of current.rows.filter((x) => x.kind === 'feature')) {
    const ref = base.rows.find((x) => x.kind === 'feature' && x.name === row.name)
    const identity = row.data?.checks?.identity
    check(
      row.status === 'PASS' &&
        identity?.revision &&
        identity.revision === ref?.data?.checks?.identity?.revision &&
        current.features?.catalog === base.features?.catalog,
      'model catalog or weight revision changed ' + row.name,
    )
  }
  for (const t of current.rows.filter((t) => t.kind === 'paths')) {
    const ref = base.rows.find((x) => x.kind === 'paths' && x.name === t.name)
    check(t.status === 'PASS' && ref?.status === 'PASS', 'incomplete path evidence')
    for (const field of ['precision', 'speculative', 'tokens', 'tokenDigest']) {
      check(t.data[field] === ref.data[field], 'path regression ' + t.name + ' ' + field)
    }
  }
  const key = (r) => r.engine + '-' + r.freeMiB
  check(benches(current).length > 0, 'no benchmarks to compare')
  for (const k of ['sm', 'name', 'driver', 'totalMiB'])
    check(current.gpu[k] === base.gpu[k], 'different GPU or driver')
  for (const row of current.rows.filter(t => t.kind === 'stress'))
    compareStress(row, base.rows.find(t => t.kind === 'stress' && t.model === row.model), limit)
  for (const row of benches(current)) {
    const ref = benches(base).find((r) => key(r) === key(row))
    const a = row.data,
      b = ref.data
    check(
      row.status === 'PASS' && ref.status === 'PASS' && a?.answer === '42' && b?.answer === '42',
      'incomplete benchmark',
    )
    for (const field of ['mode', 'memory', 'precision', 'options', 'checkpoint', 'launch']) {
      check(a[field] != null && isDeepStrictEqual(a[field], b[field]), 'incompatible ' + field)
    }
    const workload = (d) => d.rounds.map((r) => [r.prompt, r.cached, r.tokens, r.finish])
    check(isDeepStrictEqual(workload(a), workload(b)), 'different prompt, cache or decode lengths')
    row.delta = speed(row, 'Decode', a.decode, b.decode, limit)
    if (current.selection?.mode === 'release')
      row.prefillDelta = speed(row, '首轮输入速率', a.firstPromptRate, b.firstPromptRate, limit)
  }
}
