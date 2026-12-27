import { createHash } from 'node:crypto'
import { check, start } from './process.mjs'
import { libraryEnv } from './images.mjs'
import { verifiedEngine } from './hub.mjs'
import { prepareEngram } from './features/engram.mjs'

function count(group, field) {
  const v = group?.[field]
  check(Number.isSafeInteger(v) && v >= 0, 'invalid or missing counter ' + field)
  return v
}
export function counters(log, rules) {
  const lines = log.split(/\r?\n/).filter((line) => line.startsWith('FLRT_PATHS '))
  check(lines.length === 1, 'expected one FLRT_PATHS record')
  const data = JSON.parse(lines[0].slice('FLRT_PATHS '.length))
  check(data.schema === 1, 'unknown path schema')
  const g = data.graph
  const eligible = count(g, 'eligible')
  const replays = count(g, 'replays')
  const misses = count(g, 'unreplayed')
  const captures = count(g, 'recapture')
  check(
    eligible === replays + misses &&
      captures <= eligible &&
      g.rows &&
      typeof g.rows === 'object' &&
      !Array.isArray(g.rows),
    'inconsistent graph totals',
  )
  let a = 0,
    b = 0
  for (const [width, row] of Object.entries(g.rows)) {
    check(/^(?:[1-9]|1[0-6]|17\+)$/.test(width), 'invalid graph width')
    a += count(row, 'replays')
    b += count(row, 'unreplayed')
  }
  check(a === replays && b === misses, 'inconsistent graph rows')
  for (const rule of rules) {
    if (rule === 'replay')
      check(eligible > 0 && misses === 0 && captures === 0, 'graph replay missing, fallback or recapture')
    else if (rule === 'gdn') {
      const d = data.gdn
      check(
        count(d, 'eligible') > 0 &&
          d.eligible === count(d, 'fused') &&
          count(d, 'split') === 0 &&
          count(d, 'partial') === 0 &&
          count(d, 'verify_fused') > 0 &&
          count(d, 'verify_split') === 0 &&
          count(d, 'decode_split') === 0,
        'GDN not fully fused',
      )
    } else if (rule === 'moe' || rule === 'iq3') {
      const m = data[rule]
      check(
        count(m, 'eligible') > 0 &&
          count(m, 'grouped') === m.eligible &&
          count(m, 'mmq') + count(m, 'batched') === m.grouped &&
          ['per_expert', 'indexed', 'streamed', 'ungrouped'].every((k) => count(m, k) === 0),
        rule + ' grouping missing or fallback',
      )
    } else if (rule === 'kv') {
      check(
        count(data.kv, 'borrow_bytes') > 0 && count(data.kv, 'return_bytes') > 0,
        'KV borrow and return not both observed',
      )
    } else if (rule === 'streamed') {
      const m = data.moe
      check(
        count(m, 'eligible') > 0 &&
          count(m, 'streamed') === m.eligible &&
          count(m, 'per_expert') === 0 &&
          count(m, 'grouped') === 0 &&
          count(m, 'indexed') === 0,
        'expected streamed expert execution',
      )
    } else if (rule === 'prefix') {
      const runs = [...log.matchAll(/fastq4 run=(\d+) batch=1 input=(\d+) cached=(\d+) output=(\d+)/g)]
      check(
        runs.length === 2 &&
          runs[0][1] === '1' &&
          runs[1][1] === '2' &&
          runs[0][3] === '0' &&
          runs[0][2] === runs[1][2] &&
          Number(runs[1][3]) > 0 &&
          Number(runs[1][3]) <= Number(runs[1][2]),
        'expected one cold and one cached request',
      )
      data.prefix = { input: Number(runs[0][2]), cached: Number(runs[1][3]) }
    } else if (rule === 'strict') {
      check(/fastq4 sealed=1 [^\n]*denied=0 strict=1\b/.test(log), 'strict allocation guard not confirmed')
    } else throw new Error('unknown counter rule ' + rule)
  }
  return data
}

export function sequence(stdout, tokens, prefix) {
  const ids = stdout.trim().split(/\s+/)
  check(
    ids.length === tokens * (prefix ? 2 : 1) && ids.every((v) => /^\d+$/.test(v)),
    'missing greedy token IDs',
  )
  const reference = ids.slice(0, tokens).join(' ')
  if (prefix) check(reference === ids.slice(tokens).join(' '), 'cold and cached token IDs diverged')
  return createHash('sha256').update(reference).digest('hex')
}
export function adaptiveDraft(stderr) {
  const match = stderr.match(/^adaptive_draft replays=(\d+)\/(\d+) candidates(.*)$/m)
  if (!match) return undefined
  const candidates = {}
  let total = 0
  for (const pair of match[3].trim().split(/\s+/)) {
    const counts = /^(0|3|7)=(\d+)$/.exec(pair)
    check(counts && !(counts[1] in candidates) && +counts[2] > 0, 'invalid Muse draft bin')
    candidates[counts[1]] = +counts[2]
    total += +counts[2]
  }
  check(total > 0 && total === +match[2] && +match[1] <= total, 'inconsistent Muse draft evidence')
  return { replays: +match[1], rounds: total, candidates, switched: Object.keys(candidates).length > 1 }
}
export async function pathCase(cfg, item, gpu, env, artifact, work) {
  const { id, model, draft, precision, tokenizer, mtpFile, rules, tokens = 16 } = item
  const { exe, manifest } = await verifiedEngine(cfg, id, gpu.sm, artifact)
  const prefix = rules.includes('prefix')
  const prompt = prefix
    ? ' The local cache stores recently used pages in memory.'.repeat(14) +
      ' Continue the number sequence with consecutive integers, separated by commas: 1, 2, 3, 4, 5,'
    : id === 'fastq4'
      ? ' x'.repeat(128)
      : 'List the numbers one to twenty.'
  const args = manifest.smoke.map((x) => (x === '@prompt' ? prompt : x))
  args.push('--path-stats')
  if (id === 'fastq4') {
    if (prefix) {
      args[args.indexOf('--runs') + 1] = '2'
      args.push('--prefix')
    }
    args[args.indexOf('--bench') + 1] = String(tokens)
    args.push('--output-ids', '--temperature', '0')
    if (precision) args.push('--precision', precision)
    if (tokenizer) args.push('--tokenizer', tokenizer)
    if (mtpFile) args.push('--mtp-file', mtpFile)
    if (draft) args.push('--dflash', draft, '--block', '4')
    else args.push('--mtp', '3', '--draft-min-p', 'auto')
  } else if (id === 'fastmuse') {
    args[args.indexOf('--tokens') + 1] = String(tokens)
    args.push('--context', '2048', '--draft', draft, '--lookahead', 'auto:7')
  } else if (id === 'fastnano') args.push('--mtp', '3', '--draft-min-p', 'auto')
  if (id === 'fastdsv41' && !model.endsWith('.gguf')) {
    const meta = await prepareEngram(model, cfg.features?.catalog, work)
    if (meta.HOME) env = { ...env, HOME: meta.HOME }
  }
  const job = start(exe, [model, ...args], {
    env: { ...env, ...libraryEnv(cfg, gpu.sm) },
    timeout: (item.timeoutSeconds ?? 240) * 1000,
  })
  const stdout = await job.wait()
  const stderr = job.diagnostics()
  const proof = stderr
    .split(/\r?\n/)
    .filter((line) => line.startsWith('FLRT_PATHS '))
    .join('\n')
  let observed
  try {
    observed = counters(stderr, rules)
    if (id === 'fastmuse') observed.adaptive = adaptiveDraft(stderr)
  } catch (e) {
    throw new Error(e.message + ' ' + proof)
  }
  let tokenDigest
  if (id === 'fastq4' || id === 'fastmuse') {
    tokenDigest = sequence(stdout, tokens, prefix)
    if (item.digest) check(tokenDigest === item.digest, 'golden tokens changed')
  }
  const output =
    id === 'fastnano'
      ? Number(stderr.match(/input \d+ output (\d+)/)?.[1])
      : id === 'fastdsv41'
        ? Number((stderr + stdout).match(/"out"\s*:\s*(\d+)/)?.[1])
        : tokens
  check(output >= 2, 'no generation evidence')
  if (id === 'fastnano') check(/ready \(sealed\)/.test(stderr), 'FastNano memory not sealed')
  return {
    rules,
    observed,
    precision: precision ?? (model.endsWith('.gguf') ? 'gguf' : 'auto'),
    speculative: draft ? 'dflash2' : id === 'fastdsv41' ? 'dspark' : 'mtp',
    tokens: output,
    tokenDigest,
    golden: !!item.digest,
  }
}
