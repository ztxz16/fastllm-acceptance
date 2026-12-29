import { join, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'
import { setTimeout as sleep } from 'node:timers/promises'
import { device, exclusive, idle } from '../gpu.mjs'
import { libraryEnv } from '../images.mjs'
import { start, exec, signal, check, digest } from '../process.mjs'
import { verifyWeights } from '../features/catalog.mjs'
import { prepareEngram } from '../features/engram.mjs'
import { engineBinary } from '../features/run.mjs'
import {
  tokens,
  plainControl,
  controlRuns,
  verification,
  fullReplay,
  switching,
  compareOutputs,
  loan,
  exchange,
  residency,
  validPairSample,
  tensorParallel,
  offlinePenalties,
} from './evidence.mjs'

const story =
  'Write a vivid detective story about a missing violin and an unusual witness in Shanghai. Use at least 300 words and include dialogue.'
const question = 'Compute 19 + 23. Reply with just the integer, no punctuation.'
// An easy continuation can keep Muse at seven candidates for every round.
const lowAcceptance =
  'Output an unpredictable sequence of 100 unrelated Chinese characters with no spaces or numbers. Do not use phrases or repeat any character.'
const routing = 'This is a multi-language test of expert routing. 上海的春天很美。'.repeat(16) + ' '
const hy = ['--threads', '32', '--engram', 'mmap', '--chunk', '1024', '--mla', 'native', '--temperature', '0']
const ds = [
  '--engram',
  'mmap',
  '--load-threads',
  '32',
  '--chunk',
  '2048',
  '--context',
  '4096',
  '--batch',
  '1',
  '--temperature',
  '0',
]
const q4 = ['--effort', 'off', '--context', '2048', '--chunk', '1024', '--temperature', '0']

export function scenarios(id, single = false) {
  const required = ['graph', 'draft']
  if (id === 'fastnano') required.push('loan')
  if (id === 'fastdsv41') required.push('exchange', 'offlinePenalties')
  const cases = [{ name: 'verify', required }]
  if (!single) cases.push({ name: 'tp2', required: id === 'fasthy4flash' ? ['tp', 'exchange'] : ['tp'] })
  return cases
}

export function argumentsFor(id, profile, draft) {
  if (profile === 'tp2') {
    switch (id) {
      case 'fastq4':
        return [
          ...q4,
          '--runs',
          '1',
          '--tp',
          '2',
          '--pooled-memory',
          '--moe',
          'cuda:0',
          '--prompt',
          question,
          '--max-tokens',
          '16',
        ]
      case 'fastnano':
        return [
          question,
          '--tp',
          '1',
          '--context',
          '2048',
          '--temperature',
          '0',
          '--effort',
          'low',
          '--max-tokens',
          '256',
        ]
      case 'fastmuse':
        return [
          '--device',
          '0',
          '--tp',
          '1',
          '--chat',
          '--prompt',
          question,
          '--tokens',
          '32',
          '--context',
          '2048',
        ]
      case 'fastdsv41':
        return [
          ...ds,
          '--tp',
          '2',
          '--cache',
          '24,24',
          '--dspark',
          '0',
          '--prompt',
          question,
          '--max-tokens',
          '64',
        ]
      case 'fasthy4flash':
        return [
          ...hy,
          '--tp',
          '2',
          '--cache',
          '24,24',
          '--exchange',
          'auto',
          '--context',
          '4096',
          '--prompt',
          routing + question,
          '--max-tokens',
          '32',
        ]
    }
  }
  const policy = profile === 'fixed' ? '0' : 'auto'
  const length = String(tokens)
  const mtp = ['--mtp', '3', '--draft-min-p', policy, '--path-stats']
  switch (id) {
    case 'fastq4': {
      const plain = profile === 'plain'
      return [
        ...q4,
        '--runs',
        plain ? String(controlRuns) : '1',
        '--prompt',
        story,
        '--bench',
        length,
        '--output-ids',
        ...(plain ? ['--path-stats'] : mtp),
      ]
    }
    // 28 layers x 3,342,336 bytes / 8192 bytes per KV row = 11424 rows.
    // Leave 80 rows: the prompt fits, generation forces one complete column back.
    case 'fastnano':
      return [
        story,
        '--context',
        '16384',
        '--kvmem',
        '11504',
        '--budget-mib',
        '32768',
        '--max-tokens',
        length,
        '--temperature',
        '0',
        ...mtp,
      ]
    case 'fastmuse':
      return [
        '--chat',
        '--kv-cache-dtype',
        'fp8',
        '--prompt',
        lowAcceptance,
        '--tokens',
        length,
        '--context',
        '2048',
        '--ids',
        '--no-eos',
        '--draft',
        draft,
        '--lookahead',
        profile === 'fixed' ? '7' : 'auto:7',
        '--path-stats',
      ]
    case 'fastdsv41':
      return [
        ...ds,
        '--cache',
        '36',
        '--dspark',
        '5',
        '--confidence',
        policy,
        '--exchange',
        // Fill the exclusive region up to the engine's own staging reserve.
        // Auto keeps most slots replaceable without swapping their host copy.
        '2000',
        ...(profile === 'fixed' ? ['--prompt', routing + story] : []),
        '--max-tokens',
        length,
        '--path-stats',
      ]
    case 'fasthy4flash':
      return [
        ...hy,
        '--cache',
        '24',
        '--exchange',
        'off',
        '--context',
        '2048',
        '--prompt',
        story,
        '--max-tokens',
        length,
        '--no-eos',
        '--dfly',
        '3',
        '--confidence',
        policy,
        '--cuda-profile',
      ]
    default:
      throw Error('缺少高级验收适配 ' + id)
  }
}

async function hyProbe(cfg, work, sm) {
  const nvcc = cfg.compilers?.[sm] ?? process.env.CUDA_HOME ?? '/usr/local/cuda'
  const root = nvcc.endsWith('/nvcc') ? dirname(dirname(nvcc)) : nvcc
  const src = fileURLToPath(new URL('./hy-graphs.cpp', import.meta.url))
  const lib = join(work, 'hy-graphs.so')
  await exec('g++', [
    '-std=c++17',
    '-shared',
    '-O2',
    '-fPIC',
    '-I' + join(root, 'include'),
    src,
    '-L' + join(root, 'lib64'),
    '-Wl,-rpath,' + join(root, 'lib64'),
    '-lcupti',
    '-o',
    lib,
  ])
  return { lib, source: await digest(src) }
}

// One pmon interval must contain both GPUs and the actual inference PID.
// Never add peaks from different processes, replicas or points in time.
async function monitor(pid, devices, done) {
  let missing = 0
  while (!done.finished) {
    const log = await exec('nvidia-smi', ['pmon', '-i', devices.join(','), '-s', 'um', '-c', '1'], {
      timeout: 5000,
    })
    // While a context is being created or destroyed pmon can return no table.
    // Never splice an incomplete interval into the next sample.
    if (/^#\s+gpu\s+pid\b/m.test(log)) {
      const sample = residency(log, pid, devices)
      if (validPairSample(sample)) return sample
    } else {
      check(++missing <= 3, 'nvidia-smi pmon 未返回逐进程统计 ' + log.slice(0, 120))
    }
    if (!done.finished) await sleep(200)
  }
}

// Reuse the normal DSpark verification load. Only the final JSONL record may generate.
export function offlineRequests() {
  const requests = [
    { prompt: 'Hello', frequency_penalty: 0.5, max_tokens: 1 },
    { prompt: 'Hello', presence_penalty: -0.5, max_tokens: 1 },
    { prompt: 'Hello', repetition_penalty: 0, max_tokens: 1 },
    {
      name: 'verification',
      prompt: routing + story,
      frequency_penalty: 0,
      presence_penalty: 0,
      repetition_penalty: 1,
    },
  ]
  return requests.map((v) => JSON.stringify(v)).join('\n') + '\n'
}

async function launch(exe, model, args, env, cards, clean, input) {
  const proc = start(exe, [model, ...args], { env, clean, input, timeout: 600000, stderrLimit: 1024 * 1024 })
  const done = { finished: false }
  const exit = proc.wait().finally(() => {
    done.finished = true
  })
  const [out, sample] = await Promise.allSettled([
    exit,
    cards.length === 2
      ? monitor(
          proc.pid,
          cards.map((c) => c.index),
          done,
        )
      : undefined,
  ])
  if (out.status === 'rejected') throw out.reason
  if (sample.status === 'rejected') throw sample.reason
  return { stdout: out.value, stderr: proc.diagnostics(), sample: sample.value }
}

function record(checks, key, fn) {
  try {
    checks[key] = { ...fn(), status: 'PASS' }
  } catch (e) {
    checks[key] = { status: 'FAIL', error: e.message }
  }
}

export function validateResults(engine, profile, runs, data) {
  const { checks } = data
  const auto = runs.auto
  if (profile === 'tp2') {
    const { stdout, stderr, sample } = runs.tp2
    record(checks, 'tp', () => tensorParallel(engine, stdout, stderr, sample))
    if (engine === 'fasthy4flash') record(checks, 'exchange', () => exchange(engine, stdout, stderr))
    return
  }
  if (engine === 'fastdsv41')
    record(checks, 'offlinePenalties', () => offlinePenalties(auto.stdout, auto.stderr))
  const a = verification(engine, auto.stdout, auto.stderr, false)
  data.auto = a.stats
  if (engine === 'fastnano') record(checks, 'loan', () => loan(a.stats))
  if (engine === 'fastdsv41')
    record(checks, 'exchange', () => exchange(engine, auto.stdout, auto.stderr))
  const b = verification(engine, runs.fixed.stdout, runs.fixed.stderr, true)
  data.fixed = b.stats
  data.comparison = compareOutputs(a, b)
  if (engine === 'fastq4' && runs.plain) data.control = plainControl(runs.plain)
  record(checks, 'graph', () => ({ auto: fullReplay(a.stats), fixed: fullReplay(b.stats) }))
  record(checks, 'draft', () => switching(a.stats, b.stats))
}

async function runCase(cfg, work, entry, catalog, card, row, artifact) {
  const { item, engine, path } = entry
  const id = item.engine
  const data = (row.data = { checks: {}, devices: [card.index], runs: [] })
  const cards = [card]
  const pair = row.name === 'tp2'
  let draft, probe, engram
  try {
    check(!item.blocked, item.blocked)
    check(item.targets.includes(card.sm), '未配置当前 SM 的模型镜像')
    data.identity = await verifyWeights(entry)
    if (id === 'fastdsv41') {
      engram = await prepareEngram(path, cfg.features.catalog, work)
      data.identity.engram = engram.evidence
    }
    if (pair) {
      check(Number.isInteger(cfg.features.peer), '未指定 features.peer 双卡设备')
      const peer = await device(cfg.features.peer)
      check(peer.uuid !== card.uuid && peer.sm === card.sm, 'TP 需要两张同 SM 的独立 GPU')
      data.devices.push(peer.index)
      cards.push(peer)
    } else if (id === 'fastmuse') {
      const model = catalog.drafts.find((d) => d.id === 'fastmuse-dflash2' && d.family === item.family)
      draft = engine.draft ?? cfg.paths.find((p) => p.id === id && p.draft)?.draft
      check(model && draft, '缺少 FastMuse DFlash2 草稿目录或配置')
      data.draftIdentity = await verifyWeights({ model, path: draft }, true)
    } else if (id === 'fasthy4flash') {
      probe = await hyProbe(cfg, work, card.sm)
      data.probe = probe.source
    }
  } catch (e) {
    row.blocked = e.message
    throw e
  }
  const exe = await engineBinary(cfg, entry, card, artifact, data)
  const env = {
    ...(engram?.HOME ? { HOME: engram.HOME } : {}),
    CUDA_VISIBLE_DEVICES: cards.map((c) => c.uuid).join(','),
    LD_LIBRARY_PATH: [
      dirname(exe),
      artifact ? undefined : (libraryEnv(cfg, card.sm).LD_LIBRARY_PATH ?? process.env.LD_LIBRARY_PATH),
    ]
      .filter(Boolean)
      .join(':'),
    ...(probe ? { CUDA_INJECTION64_PATH: probe.lib } : {}),
  }
  const run = async () => {
    const outputs = {}
    const profiles = pair ? ['tp2'] : ['auto', 'fixed']
    if (!pair && id === 'fastq4') profiles.push('plain')
    for (const profile of profiles) {
      const args = argumentsFor(id, profile, draft)
      const embedded = args.map((x) => (x === draft ? '@draft' : x))
      const start = Date.now()
      const record = { profile, args: embedded }
      data.runs.push(record)
      try {
        const input = id === 'fastdsv41' && profile === 'auto' ? offlineRequests() : undefined
        outputs[profile] = await launch(exe, path, args, env, cards, !!artifact, input)
        Object.assign(record, outputs[profile].sample)
      } finally {
        record.ms = Date.now() - start
        await Promise.all(cards.map((c) => idle(c, true)))
        record.released = true
      }
    }
    validateResults(id, row.name, outputs, data)
    if (data.control && !data.control.equal)
      console.warn('REVIEW', item.id, '关闭推测后重复解码首次分歧', data.control.firstDifference, 'token')
    if (data.comparison?.equal === false)
      console.warn(
        'REVIEW',
        item.id,
        '动态与固定输出首次分歧',
        data.comparison.firstDifference,
        data.comparison.unit,
      )
    const failed = row.rules.filter((k) => data.checks[k]?.status !== 'PASS')
    check(!failed.length, failed.map((k) => data.checks[k]?.error ?? k).join(' · '))
    return data
  }
  let entered = false
  async function acquire(index) {
    if (index < cards.length) return exclusive(cards[index], () => acquire(index + 1))
    entered = true
    return run()
  }
  try {
    return await acquire(0)
  } catch (e) {
    if (!entered || e.message.includes('is occupied')) row.blocked = e.message
    throw e
  }
}

export async function advanced(cfg, report, work, catalog, card, add, test, persist, verified) {
  const s = report.selection
  const tasks = []
  for (const entry of catalog.items) {
    const { id, engine } = entry.item
    if ((s.model && id !== s.model) || (s.engine && engine !== s.engine)) continue
    for (const { name, required } of scenarios(engine, s.single)) {
      const row = add('advanced', { engine, model: id, name, sm: card.sm, gpu: card.index, rules: required })
      tasks.push({ entry, row })
    }
  }
  check(tasks.length, '没有匹配的高级验收模型')
  await persist()
  for (const { entry, row } of tasks) {
    signal.throwIfAborted()
    await test(row, async () => {
      const artifact = verified?.(row)
      if (verified) check(artifact, '高级验收缺少已核验的候选包')
      return runCase(cfg, work, entry, catalog, card, row, artifact)
    })
    await persist()
  }
  if (tasks.some((t) => t.row.data?.devices?.length === 2))
    report.devices = [...new Set([...report.devices, cfg.features.peer])]
}

// Diagnostic runs distinguish a path regression from an output mismatch.
// Release requires both evidence sets and exact agreement on this greedy case.
export function checkAdvanced(models, rows, sm) {
  const issues = []
  for (const item of models) {
    for (const { name, required } of scenarios(item.engine)) {
      const matches = rows.filter((t) => t.kind === 'advanced' && t.name === name && t.model === item.id)
      const [t] = matches
      if (
        matches.length !== 1 ||
        t.status !== 'PASS' ||
        t.engine !== item.engine ||
        t.sm !== sm ||
        t.data?.identity?.revision !== item.revision ||
        (item.engine === 'fastdsv41' && !t.data?.identity?.engram?.sha256) ||
        !required.every((k) => t.data?.checks?.[k]?.status === 'PASS') ||
        (name === 'tp2' && !validPairSample(t.data?.checks?.tp))
      ) {
        issues.push(item.id + ' ' + name + ' 缺少完整证据')
      } else if (
        name === 'verify' &&
        (!t.data.comparison?.equal || !t.data.auto?.digest || t.data.auto.digest !== t.data.fixed?.digest)
      ) {
        issues.push(item.id + ' 动态与固定输出需复核')
      }
      if (name === 'verify' && item.engine === 'fastq4') {
        const c = t?.data?.control
        if (!c?.equal || c.digests?.length !== controlRuns || !c.digests[0] || new Set(c.digests).size !== 1)
          issues.push(item.id + ' 普通解码重复性需复核')
      }
    }
  }
  check(models.length && !issues.length, 'P2 未通过 ' + issues.join(' · '))
}
