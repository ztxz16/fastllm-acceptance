import { setTimeout as sleep } from 'node:timers/promises'
import { dirname } from 'node:path'
import { check, signal } from '../process.mjs'
import { withHub } from '../hub.mjs'
import { idle } from '../gpu.mjs'
import { profiles, verifyWeights } from './catalog.mjs'
import { launch, stop, metrics, engineBinary } from './run.mjs'

const prompt = (content) => [{ role: 'user', content }]
const stream = { stream: true, stream_options: { include_usage: true }, max_tokens: 96 }

export async function burst(api, n, deadline) {
  const begin = performance.now()
  let peak = 0, finished = 0
  const jobs = Array.from({ length: n }, async (_, i) => {
    const id = String(101 + i)
    try {
      const msg = prompt('Repeat the number ' + id + ' exactly 20 times separated by spaces. Only output numbers.')
      const r = await api.chat(msg, stream, deadline)
      const words = r.text?.match(/\d+/g)
      check(words?.length >= 8 && words.every((x) => x === id), 'concurrent output missing or crossed, slot ' + i)
      return r.output
    } finally {
      finished++
    }
  })
  const done = Promise.allSettled(jobs)
  try {
    while (!finished && peak < n) {
      deadline.throwIfAborted()
      peak = Math.max(peak, (await api.call('api.state', {}, deadline)).active)
      if (peak < n) await sleep(3, undefined, { signal: deadline })
    }
  } finally {
    await done
  }
  const tokens = (await Promise.all(jobs)).reduce((a, b) => a + b, 0)
  const ms = performance.now() - begin
  return { concurrency: n, peak, tokens, ms, tokensPerSecond: tokens * 1000 / ms }
}

export async function longInput(api, size, deadline) {
  const key = size === 8192 ? '8217' : '5493'
  const text = 'The archive access code is ' + key + '. Remember it.\n' + ' tree'.repeat(size) +
    '\nWhat is the archive access code at the beginning? Reply only with the digits.'
  const begin = performance.now()
  const r = await api.chat(prompt(text), { max_tokens: 16 }, deadline)
  const ms = performance.now() - begin
  check(r.input >= size && r.input <= size + 512 && !r.cached, 'long input truncated or cached: ' + r.input)
  check(r.text === key && ['stop', 'eos'].includes(r.finish), 'long-context retrieval failed at ' + size)
  return { size, input: r.input, output: r.output, ms, retrieved: true }
}

function checkRequests({ requests }, count) {
  check(requests.started === count && requests.succeeded === count && requests.failed === 0 &&
    requests.rejected === 0 && requests.active === 0, 'incomplete request accounting')
}

export function checkBurst(b, n, before) {
  const { speculative, graph, tokens } = b.stats
  const prior = before?.stats
  check(b.concurrency === n && b.peak === n, 'Hub peak ' + b.peak + ' below ' + n)
  checkRequests(b.stats, (prior?.requests.succeeded ?? 0) + n)
  check(Number.isSafeInteger(b.tokens) && b.tokens > 0 && Number.isFinite(b.ms) && b.ms > 0 &&
    tokens.output === (prior?.tokens.output ?? 0) + b.tokens, 'incomplete token accounting')
  const proposed = speculative.proposed - (prior?.speculative.proposed ?? 0)
  const accepted = speculative.accepted - (prior?.speculative.accepted ?? 0)
  const replays = graph.batch_replays - (prior?.graph.batch_replays ?? 0)
  check(speculative.method === 'mtp' && [proposed, accepted].every(Number.isSafeInteger) &&
    proposed >= accepted && accepted > 0, 'no active MTP in burst ' + n)
  check(Number.isSafeInteger(replays) && replays > 0, 'no batch graph replay in burst ' + n)
  return { proposed, accepted, replays }
}

function phases(only) {
  if (only === 'combined') return ['combined']
  if (only === 'long') return ['long']
  if (only === 'concurrency') return ['stress']
  check(only === undefined, 'unknown stress scenario')
  return ['long', 'stress']
}

export function checkStress(data, only) {
  check(data?.released && data.identity?.revision, 'missing stress evidence')
  for (const name of phases(only)) {
    const plan = data[name + 'Load']?.plan
    check(plan?.mode === 'gpu' && plan.parallel === 'single' &&
      Object.entries(profiles[name]).every(([k, v]) =>
        k === 'offload' ? v === 'deny' : plan[k] === (k === 'prefix_cache' ? v === 'on' : v)),
      'incompatible stress plan: ' + name)
  }
  if (only !== 'long') {
    check(data.bursts?.length === 2, 'missing concurrency evidence')
    checkBurst(data.bursts[0], 8)
    checkBurst(data.bursts[1], 32, data.bursts[0])
  }
  if (only !== 'concurrency') checkLong(data, only === 'combined' ? data.bursts[1].stats : undefined)
}

function checkLong(data, prior) {
  check(data.long?.length === 2, 'missing long context evidence')
  for (const [i, size] of [8192, 32768].entries()) {
    const r = data.long[i]
    check(r.size === size && Number.isSafeInteger(r.input) && r.input >= size && r.input <= size + 512 &&
      Number.isSafeInteger(r.output) && r.output > 0 && r.retrieved &&
      Number.isFinite(r.ms) && r.ms > 0, 'missing retrieval evidence at ' + size)
    check(Number.isSafeInteger(r.graphRows) && r.graphRows >= size && r.graphRows <= r.input,
      'insufficient prefill graph coverage at ' + size)
  }
  checkRequests(data.metrics, (prior?.requests.succeeded ?? 0) + 2)
  const { tokens, graph } = data.metrics
  check(graph?.prefill_rows === (prior?.graph.prefill_rows ?? 0) + data.long[0].graphRows + data.long[1].graphRows,
    'inconsistent prefill graph counters')
  check(tokens.cached === 0 && ['input', 'output'].every(k =>
    tokens[k] === (prior?.tokens[k] ?? 0) + data.long[0][k] + data.long[1][k]),
    'inconsistent long input or cache counters')
}

export async function stress(cfg, work, entry, gpu, env, row, artifact, only) {
  const { item, path } = entry
  check(item.id === 'fastq4' && !item.blocked && item.targets.includes(gpu.sm), 'missing FastQ4 NVFP4 target')
  const data = row.data = { identity: await verifyWeights(entry), bursts: [], long: [] }
  const exe = await engineBinary(cfg, entry, gpu, artifact, data)
  const connected = { id: item.id, model: path, exe, libraryDir: dirname(exe), staged: !!artifact }
  // Give the next planner a fresh inventory. An idle HTTP endpoint may still
  // have GPU memory pending release from the previous server process.
  for (const profile of phases(only)) {
    try {
      await withHub(cfg, work, gpu, env, connected, async (hub) => {
        const evidence = data[profile + 'Load'] = {}
        const api = await launch(hub, item, gpu, profile, evidence)
        let failure
        try {
          const deadline = AbortSignal.any([signal, AbortSignal.timeout(60000)])
          if (profile !== 'long') {
            // Establish all HTTP connections before measuring short bursts.
            await Promise.all(Array.from({ length: 32 }, () => api.get('models', deadline)))
            for (const n of [8, 32]) {
              const result = await burst(api, n, deadline)
              const stats = await metrics(api, evidence.caps)
              const current = { ...result, stats }
              data.bursts.push(current)
              current.delta = checkBurst(current, n, data.bursts.at(-2))
            }
          }
          if (profile !== 'stress') {
            const prior = profile === 'combined' ? data.bursts.at(-1).stats : undefined
            let rows = prior ? prior.graph.prefill_rows : 0
            for (const size of [8192, 32768]) {
              const record = await longInput(api, size, deadline)
              data.long.push(record)
              data.metrics = await metrics(api, evidence.caps)
              record.graphRows = data.metrics.graph.prefill_rows - rows
              rows = data.metrics.graph.prefill_rows
            }
            checkLong(data, prior)
            evidence.validated = true
          }
        } catch (err) {
          failure = err
          throw err
        } finally {
          await stop(hub.call, item.id).catch((err) => {
            if (!failure) throw err
            evidence.stopError = err.message
          })
        }
      })
    } finally {
      await idle(gpu, true)
    }
  }
  data.released = true
  checkStress(data, only)
  return data
}
