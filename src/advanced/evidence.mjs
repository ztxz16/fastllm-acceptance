import { createHash } from 'node:crypto'
import { check } from '../process.mjs'
import { counters, adaptiveDraft } from '../paths.mjs'

export const tokens = 96
export const controlRuns = 3
const integer = (v) => Number.isSafeInteger(v) && v >= 0
const hash = (s) => createHash('sha256').update(s).digest('hex')
const sum = (xs) => xs.reduce((a, b) => a + b, 0)

function tokenIds(stdout) {
  const raw = stdout.trim().split(/\s+/)
  check(
    raw.length === tokens && raw.every((v) => /^\d+$/.test(v) && integer(+v)),
    'wrong number of token IDs',
  )
  return raw.map(Number)
}

// Repeat in one process so a change in the model, loading layout or GPU cannot
// explain a mismatch. Verify uncached greedy decoding independently of MTP.
export function plainControl({ stdout, stderr }) {
  const { graph } = counters(stderr, ['strict'])
  const lines = stdout.trim().split(/\r?\n/)
  const runs = [
    ...stderr.matchAll(/^fastq4 run=(\d+) batch=1 input=(\d+) cached=0 output=(\d+).* fetches=(\d+)$/gm),
  ]
  check(
    graph.eligible === 0 &&
      !/^fastq4 MTP rounds=/m.test(stderr) &&
      lines.length === controlRuns &&
      runs.length === controlRuns &&
      runs.every(
        ([, run, input, out, fetches], i) =>
          +run === i + 1 && +input > 0 && input === runs[0][2] && +out === tokens && +fetches === tokens,
      ),
    'invalid Q4 ordinary decode control',
  )
  const outputs = lines.map(tokenIds)
  const digests = outputs.map((ids) => hash(JSON.stringify(ids)))
  const i = outputs[0].findIndex((id, j) => outputs.some((ids) => ids[j] !== id))
  return {
    digests,
    equal: i < 0,
    firstDifference: i < 0 ? undefined : i + 1,
    ids: i < 0 ? undefined : outputs.map((ids) => ids[i]),
  }
}

function only(text, pattern) {
  const hits = [...text.matchAll(pattern)]
  check(hits.length === 1, 'expected one evidence record ' + pattern)
  return hits[0].slice(1)
}
function result(stdout) {
  const r = JSON.parse(only(stdout, /^RESULT (.+)$/gm)[0])
  check(
    integer(r.in) &&
      r.in > 0 &&
      integer(r.out) &&
      r.out >= 1 &&
      r.ids?.length === r.out &&
      r.ids.every(integer) &&
      typeof r.text === 'string',
    'invalid generation result',
  )
  return r
}

export function offlinePenalties(stdout, stderr) {
  const errors = stderr.match(/^ERROR .+$/gm) ?? []
  const keys = ['frequency_penalty', 'presence_penalty', 'repetition_penalty']
  check(
    errors.length === keys.length && keys.every((key, i) => errors[i].includes(key)),
    'expected a rejection for each invalid JSONL penalty',
  )
  check(result(stdout).name === 'verification', 'expected only the valid JSONL request to generate')
  return { rejected: errors.length, accepted: 1 }
}

// HY CLI --cuda-profile brackets a single request. In this exact batch=1,
// context=2048 layout seal() captures DFly-3 first, then target rows 1..4.
// Confirm that layout against independent token, round and proposal counts.
export function hyGraphs(stderr, r) {
  const trace = JSON.parse(only(stderr, /^QA_HY_GRAPHS (.+)$/gm)[0])
  const v = trace.launches
  check(
    r.verify_graphs === 4 &&
      trace.errors === 0 &&
      Array.isArray(v) &&
      v.length === 5 &&
      v.every(integer) &&
      integer(trace.recapture) &&
      r.in > 1 &&
      r.in + r.out < 2048,
    'unexpected HY capture layout or missing CUPTI evidence',
  )
  const [draft, decode, ...verify] = v
  check(
    draft >= r.verify &&
      draft <= r.rounds &&
      sum(verify) === r.verify &&
      sum(verify) + decode === r.rounds &&
      r.accepted + r.rounds + 1 === r.out,
    'HY graph launches disagree with decode rounds',
  )
  return {
    eligible: r.verify,
    replays: sum(verify),
    unreplayed: 0,
    recapture: trace.recapture,
    rows: Object.fromEntries(verify.map((n, i) => [i + 2, { replays: n, unreplayed: 0 }])),
    decode,
    draft,
    source: 'cupti',
  }
}

export function verification(engine, stdout, stderr, fixed) {
  let ids, proposed, accepted, graph, kv, window, threshold
  const slots = engine === 'fastmuse' ? 7 : engine === 'fastdsv41' ? 5 : 3
  if (engine !== 'fasthy4flash') {
    const paths = counters(stderr, engine === 'fastq4' ? ['strict'] : [])
    graph = paths.graph
    kv = paths.kv
  }
  if (engine === 'fastq4') {
    const [rounds, p, a, t] = only(
      stderr,
      /^fastq4 MTP rounds=(\d+) proposed=(\d+) accepted=(\d+) threshold=([\d.]+) batched=0$/gm,
    ).map(Number)
    const [output, fetches] = only(
      stderr,
      /^fastq4 run=1 batch=1 input=\d+ cached=0 output=(\d+).* fetches=(\d+)$/gm,
    ).map(Number)
    check(
      output === tokens &&
        fetches + a === output &&
        rounds >= graph.eligible &&
        rounds <= fetches &&
        fetches - rounds <= 2 &&
        (fixed ? t === 0 : t > 0 && t <= 1),
      'invalid Q4 MTP totals or threshold',
    )
    proposed = p
    accepted = a
    threshold = t
  } else if (engine === 'fastnano') {
    const [input, output] = only(stderr, /^input (\d+) output (\d+) first /gm).map(Number)
    const [a, p] = only(stderr, /^MTP accepted (\d+)\/(\d+)$/gm).map(Number)
    const [floor, limit] = only(stderr, /^model [\d.]+s device 0 experts (\d+)\.\.(\d+) GPU /gm).map(Number)
    check(
      /ready \(sealed\)/.test(stderr) &&
        input > 0 &&
        output === tokens &&
        stdout.trim() &&
        graph.eligible + a <= output - 1,
      'invalid Nano generation',
    )
    window = { input, output, floor, limit }
    proposed = p
    accepted = a
  } else if (engine === 'fastmuse') {
    const [out, rounds, a, p] = only(
      stderr,
      /^batch=1 tokens=(\d+) rounds=(\d+) accepted=(\d+)\/(\d+) /gm,
    ).map(Number)
    check(out === tokens && rounds >= graph.eligible, 'invalid Muse generation')
    proposed = p
    accepted = a
    if (!fixed) {
      check((stderr.match(/^adaptive_draft /gm) ?? []).length === 1, 'missing Muse window trace')
      const trace = adaptiveDraft(stderr)
      check(
        trace?.rounds === rounds &&
          trace.replays >= graph.replays &&
          trace.replays <= graph.replays + (trace.candidates[0] ?? 0) &&
          rounds === graph.eligible + (trace.candidates[0] ?? 0) &&
          [3, 7].every(
            (k) =>
              (trace.candidates[k] ?? 0) ===
              (graph.rows[k + 1]?.replays ?? 0) + (graph.rows[k + 1]?.unreplayed ?? 0),
          ),
        'Muse candidate and graph histograms disagree',
      )
      window = trace
    }
  } else {
    const r = result(stdout)
    check(
      r.out === tokens && integer(r.verify) && integer(r.rounds) && r.verify <= r.rounds,
      'short or invalid CLI result',
    )
    ids = r.ids
    accepted = r.accepted
    proposed = r.draft
    if (engine === 'fasthy4flash') graph = hyGraphs(stderr, r)
    else {
      // DSpark can run an anchor alone on the one-row verification graph.
      // The CLI counts that launch in verify_graphs but not in verify or draft.
      const one = graph.rows[1]
      const anchors = one ? one.replays + one.unreplayed : 0
      // The engine records every accepted draft before the client clips the
      // last block at max_tokens. At most one suffix can be pending.
      const pending = r.accepted + r.rounds + 1 - r.out
      check(
        engine === 'fastdsv41' &&
          r.verify + anchors === graph.eligible &&
          graph.eligible <= r.rounds &&
          r.verify_graphs === graph.replays &&
          integer(pending) &&
          pending <=
            Math.min(r.accepted, slots, Math.max(0, ...Object.keys(graph.rows).map((k) => Number(k) - 1))),
        'DSpark verifier and graph counts disagree',
      )
      if (pending) window = { pending }
      if (one) {
        const { 1: anchor, ...rows } = graph.rows
        graph = {
          ...graph,
          rows,
          anchor,
          eligible: r.verify,
          replays: graph.replays - anchor.replays,
          unreplayed: graph.unreplayed - anchor.unreplayed,
        }
      }
    }
  }
  if (engine === 'fastq4' || engine === 'fastmuse') {
    ids = tokenIds(stdout)
  }
  const histogram = {}
  for (const [key, v] of Object.entries(graph.rows)) {
    const width = Number(key) - 1
    check(integer(width) && width >= 1 && width <= slots, 'unexpected single-request verification width')
    if (v.replays + v.unreplayed) histogram[width] = v.replays + v.unreplayed
  }
  check(
    integer(proposed) &&
      integer(accepted) &&
      accepted <= proposed &&
      graph.eligible <= tokens - 1 &&
      proposed === sum(Object.entries(histogram).map(([k, n]) => Number(k) * n)),
    'proposal and verification counts disagree',
  )
  const output = ids ?? Array.from(stdout.replace(/\r?\n$/, ''))
  return {
    output,
    stats: {
      graph,
      histogram,
      slots,
      proposed,
      accepted,
      threshold,
      window,
      kv,
      digest: hash(JSON.stringify(output)),
      unit: ids ? 'token' : 'character',
    },
  }
}

export function fullReplay(stats) {
  const { graph: g } = stats
  check(
    g.eligible > 0 && g.replays === g.eligible && g.unreplayed === 0 && !g.recapture && !g.anchor?.unreplayed,
    '验证整图未执行、出现回退或运行时重新捕获',
  )
  return { eligible: g.eligible, replays: g.replays, rate: 1 }
}

// Each nonempty verifier consumes at least one token. In a batch of one,
// a fixed cap of K can produce at most K-1 short nonempty windows at the end.
export function switching(a, b) {
  const { slots: k } = a
  const short = (x) => x.graph.eligible - (x.histogram[k] ?? 0)
  const tail = a.window?.candidates ? 0 : k - 1
  check(k === b.slots && b.histogram[k] > 0 && short(b) <= tail, '固定宽度对照异常')
  check(a.proposed > 0 && a.accepted > 0, '没有有效草稿')
  const widths = Object.values(a.histogram)
  // Muse also reports genuine no-draft steps, without output-length truncation.
  if (a.window?.candidates?.[0]) widths.push(a.window.candidates[0])
  check(
    widths.length >= 2 && sum(widths) - Math.max(...widths) > tail,
    '无法排除固定宽度或末尾截短，未证实动态选宽',
  )
  return { histogram: a.window?.candidates ?? a.histogram, fixed: b.histogram, tailLimit: tail }
}

export function compareOutputs(a, b) {
  let same = 0
  while (same < a.output.length && a.output[same] === b.output[same]) same++
  return {
    equal: a.stats.digest === b.stats.digest,
    unit: a.stats.unit,
    commonPrefix: same,
    firstDifference: a.stats.digest === b.stats.digest ? undefined : same + 1,
    ids: a.stats.unit === 'token' && same < a.output.length ? [a.output[same], b.output[same]] : undefined,
  }
}

export function loan(stats) {
  // Nano 95B: 28 routed layers, one 3,342,336-byte expert per layer per column.
  const bytes = (28 * 4096 * 768 * 17) / 16
  const { input, output, floor, limit } = stats.window
  const { borrow_bytes: b, return_bytes: r } = stats.kv ?? {}
  const boundary = 11504 - bytes / 8192
  check(limit === floor + 1 && input <= boundary && input + output - 1 > boundary, 'KV 容量边界未跨越')
  check(
    integer(b) && integer(r) && r >= bytes && b >= r && !(r % bytes) && !(b % bytes),
    '未观察到完整专家列的双向 KV 借还',
  )
  return { borrowBytes: b, returnBytes: r, boundary, floor, limit }
}

export function exchange(engine, stdout, stderr) {
  if (engine === 'fasthy4flash') {
    const r = result(stdout)
    check(
      integer(r.exchanged) &&
        r.exchanged > 0 &&
        integer(r.expert_hits) &&
        integer(r.expert_lookups) &&
        r.expert_hits > 0 &&
        r.expert_hits < r.expert_lookups &&
        r.exchanged <= r.expert_lookups - r.expert_hits &&
        r.in >= 128,
      '未观察到真实专家交换或路由统计不一致',
    )
    return { replacements: r.exchanged, hits: r.expert_hits, lookups: r.expert_lookups }
  }
  check(engine === 'fastdsv41', 'unknown exchange source')
  const swaps = [
    ...stderr.matchAll(/Block32 exchange cuda:(\d+): (\d+) exclusive slots, (\d+) replacements/g),
  ]
  check(
    swaps.length &&
      swaps.every(([, id, n, v]) => +id === 0 && +n > 0 && integer(+v)) &&
      swaps.some((x) => +x[3] > 0),
    '未观察到 Block32 实际替换',
  )
  return { replacements: sum(swaps.map((x) => +x[3])) }
}

export function residency(log, pid, devices) {
  const columns = only(log, /^#\s+(gpu\s+pid\s+.*)$/gm)[0]
    .trim()
    .split(/\s+/)
  const sm = columns.indexOf('sm'),
    fb = columns.indexOf('fb')
  check(
    sm >= 2 && fb >= 2 && devices.length === 2 && devices[0] !== devices[1],
    'invalid pmon telemetry columns or devices',
  )
  const rankMiB = [0, 0],
    smPercent = [0, 0],
    seen = new Set()
  for (const line of log.split(/\r?\n/)) {
    const fields = line.trim().split(/\s+/)
    const idx = devices.indexOf(+fields[0])
    if (idx < 0 || +fields[1] !== pid) continue
    check(!seen.has(idx), 'duplicate GPU sample')
    seen.add(idx)
    const value = (i) => (fields[i] === '-' ? 0 : Number(fields[i]))
    rankMiB[idx] = value(fb)
    smPercent[idx] = value(sm)
    check(
      integer(rankMiB[idx]) && integer(smPercent[idx]) && smPercent[idx] <= 100,
      'invalid per-process GPU telemetry',
    )
  }
  return { rankMiB, smPercent }
}

export function validPairSample(sample) {
  return (
    sample?.rankMiB?.length === 2 &&
    sample.rankMiB.every((x) => integer(x) && x >= 1024) &&
    sample.smPercent?.length === 2 &&
    sample.smPercent.every((x) => integer(x) && x > 0 && x <= 100)
  )
}

export function tensorParallel(engine, stdout, stderr, sample) {
  check(validPairSample(sample), '缺少同一推理进程在两卡同时驻留和计算的证据')
  let text = stdout.trim()
  if (engine === 'fastq4') {
    check(
      /\[Qwen4 TP\] 2 ranks ready\b/.test(stderr) && /fastq4 run=1 batch=1 .* output=[1-9]\d* /.test(stderr),
      'missing two Qwen4 TP ranks',
    )
  } else if (engine === 'fasthy4flash') {
    for (const rank of [0, 1])
      check(
        new RegExp('^RANK ' + rank + ' gpu_experts_GiB=[1-9]', 'm').test(stderr),
        'missing HY expert shard',
      )
    text = result(stdout).text.trim()
  } else if (engine === 'fastdsv41') text = result(stdout).text.trim()
  else if (engine === 'fastnano') text = text.split('</think>').at(-1).trim()
  else check(engine === 'fastmuse', 'unexpected TP engine')
  check(text === '42', '双卡短答不正确')
  return { ...sample, answer: text }
}
