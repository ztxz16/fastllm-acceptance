import { mkdtemp, open, readFile, readdir, stat } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import { join } from 'node:path'
import { setTimeout as sleep } from 'node:timers/promises'
import { check, exec, start, digest, signal } from './process.mjs'
import { build, libraryEnv } from './images.mjs'

const options = { context: 4096, concurrency: 1, speculative: 'off' }
// Cheap checkpoint identity for repeat runs on one host, not a weight checksum.
async function fingerprint(model) {
  const hash = createHash('sha256')
  const names = (await readdir(model)).sort()
  for (const name of names) {
    const path = join(model, name)
    if (/^(config|params|tokenizer_config)\.json$|\.index\.json$/.test(name))
      hash.update(name + (await digest(path)))
    if (/\.(safetensors|gguf)$/.test(name)) {
      const { size, mtimeMs } = await stat(path)
      hash.update(JSON.stringify([name, size, mtimeMs]))
    }
  }
  check(
    names.some((n) => /\.(safetensors|gguf)$/.test(n)),
    'checkpoint has no weight shards',
  )
  return hash.digest('hex')
}
const median = (items) => items.sort((a, b) => a - b)[1]
export function measure(capture, id) {
  const { engine, rounds } = capture
  check(
    capture.schema === 'fastllm.capture.v1' &&
      engine?.id === id &&
      engine.context === options.context &&
      engine.concurrency === 1 &&
      Array.isArray(rounds) &&
      rounds.length === 4,
    'invalid Hub capture',
  )
  for (const r of rounds) {
    check(
      r.done === true &&
        ['length', 'stop', 'eos'].includes(r.finish) &&
        [r.first_us, r.last_us, r.cached, r.tokens, r.prompt].every(Number.isSafeInteger) &&
        r.first_us > 0 &&
        r.last_us > r.first_us &&
        r.tokens >= 2 &&
        r.cached >= 0 &&
        r.prompt >= r.cached &&
        r.prompt > 0,
      'invalid or incomplete measurement ' + JSON.stringify(r),
    )
  }
  const steady = rounds.slice(1)
  const first = rounds[0]
  check(first.cached === 0, 'first prompt already cached')
  return {
    rounds,
    decode: median(steady.map((r) => ((r.tokens - 1) * 1e6) / (r.last_us - r.first_us))),
    ttft: median(steady.map((r) => r.first_us / 1000)),
    firstPromptRate: ((first.prompt - first.cached) * 1e6) / first.first_us,
  }
}

export function verifyPlan(plan, gpu, expected, id) {
  check(
    plan.engine === id &&
      plan.devices?.length === 1 &&
      plan.devices[0] === gpu.index &&
      plan.hardware?.length === 1 &&
      plan.hardware[0].sm === gpu.sm &&
      plan.hardware[0].id === gpu.index,
    'Hub device or engine mismatch',
  )
  const observed = plan.hardware[0].free
  check(
    Math.abs(observed - gpu.freeMiB) <= 128 &&
      plan.gpu_mib === Math.min(observed - 1024, Math.floor(gpu.totalMiB * 0.9)),
    'Hub did not honor available memory',
  )
  check(Array.isArray(plan.plans), 'missing plan list')
  const first = plan.plans[0]
  const mode = first?.mode ?? (plan.plans.length === 0 && plan.gpu_short_mib > 0 ? 'shortage' : 'invalid')
  check(mode === expected, 'expected ' + expected + ', observed ' + mode)
  if (first)
    check(
      first.context === options.context &&
        first.concurrency === 1 &&
        first.speculative === 'off' &&
        first.estimate_mib.peak <= plan.gpu_mib,
      'unexpected launch parameters',
    )
  return {
    mode,
    budgetMiB: plan.gpu_mib,
    shortMiB: plan.gpu_short_mib ?? 0,
    estimateMiB: first?.estimate_mib.peak,
    precision: first?.precision,
    memory: first?.memory,
    options,
  }
}

async function poll(read, ready, ms) {
  const end = Date.now() + ms
  while (Date.now() < end) {
    signal.throwIfAborted()
    const s = await read()
    check(!s.error && s.status !== 'failed' && s.engine?.status !== 'failed', s.error || 'Hub task failed')
    if (ready(s)) return s
    await sleep(300)
  }
  throw new Error('Hub task timed out')
}

export async function verifiedEngine(cfg, id, sm, artifact) {
  const e = cfg.engines.find((e) => e.id === id)
  const dir = build(cfg, e, sm)
  const exe = join(dir, id)
  const cache = await readFile(join(dir, 'CMakeCache.txt'), 'utf8')
  const src = cache.match(/^CMAKE_HOME_DIRECTORY:INTERNAL=(.+)$/m)?.[1]
  check(src, 'missing CMake source path')
  const manifestPath = join(src, 'acceptance.json')
  check((await digest(manifestPath)) === artifact.manifest, 'engine manifest changed')
  const manifest = JSON.parse(await readFile(manifestPath, 'utf8'))
  check(
    (await digest(exe)) === artifact.exe &&
      (!manifest.library || (await digest(join(dir, manifest.library))) === artifact.image),
    'binary changed since inspection',
  )
  return { exe, manifest }
}
async function engineTail(home, previous) {
  const file = (await readdir(home)).find((f) => /^engine-\d+\.log$/.test(f) && !previous.has(f))
  if (!file) return ''
  const handle = await open(join(home, file))
  try {
    const { size } = await handle.stat()
    const { buffer, bytesRead } = await handle.read(Buffer.alloc(2000), 0, 2000, Math.max(0, size - 2000))
    return buffer.toString('utf8', 0, bytesRead).trim()
  } finally {
    await handle.close()
  }
}

export async function exercise(cfg, work, item, live, env, artifact, managedHome) {
  const { id, action, expect } = item
  const e = cfg.engines.find((e) => e.id === id)
  const { exe } = await verifiedEngine(cfg, id, live.sm, artifact)
  const key = 'FASTLLM_HUB_' + id.toUpperCase()
  const isolated = {
    ...env,
    ...(managedHome ? {} : { ...libraryEnv(cfg, live.sm), [key]: exe }),
    FASTLLM_HUB_HOME: managedHome ?? (await mkdtemp(join(work, 'hub-'))),
    [id === 'fastq4' ? 'FASTLLM_HUB_QWEN4_DIR' : key + '_DIR']: e.model,
  }
  const hub = start(cfg.hub, ['serve', '0'], { env: isolated, clean: !!managedHome, timeout: 560000 })
  try {
    const url = await hub.ready(/http:\/\/127\.0\.0\.1:\d+\//)
    async function call(method, params = {}) {
      const res = await fetch(url + 'api/v1', {
        method: 'POST',
        headers: { Origin: url.slice(0, -1), 'X-FastLLM-Hub': '1', 'Content-Type': 'application/json' },
        body: JSON.stringify({ version: 1, request_id: 'qa', method, params }),
        signal: AbortSignal.any([signal, AbortSignal.timeout(30000)]),
      })
      const data = await res.json()
      check(res.ok && data.result && !data.error, method + ' ' + JSON.stringify(data.error ?? res.status))
      return data.result
    }
    const ticket = await call('engine.plan', { id, options })
    const plan = await poll(
      () => call('engine.plan.read', { id: ticket.plan_id }),
      (p) => p.status === 'ready',
      30000,
    )
    const result = verifyPlan(plan, live, expect, id)
    if (action === 'plan') return result
    const previous = new Set(await readdir(isolated.FASTLLM_HUB_HOME))
    let failure
    try {
      const begin = Date.now()
      await call('engine.start', { id, plan_id: plan.plan_id, candidate: 0 })
      await poll(
        () => call('studio.state'),
        (s) => s.engine.status === 'ready',
        300000,
      )
      const loadMs = Date.now() - begin
      if (action === 'health') return { ...result, loadMs }
      const json = await exec(cfg.hub, ['--connect', new URL(url).port, 'bench', 'card', '--json'], {
        env: isolated,
        clean: !!managedHome,
        timeout: 120000,
      })
      const capture = JSON.parse(json)
      check(capture.engine?.plan?.mode === result.mode, 'benchmark used another plan')
      const metrics = measure(capture, id)
      const ticket = await call('chat.send', {
        id,
        temperature: 0,
        max_tokens: 256,
        messages: [
          { role: 'user', content: 'Compute 19 + 23. Reply with just the integer, no punctuation.' },
        ],
      })
      const reply = await poll(
        () => call('chat.read', ticket),
        (s) => s.done === true,
        40000,
      )
      check(
        reply.text?.trim() === '42' && ['eos', 'stop'].includes(reply.finish),
        'answer check failed, finish=' + reply.finish,
      )
      return {
        ...result,
        loadMs,
        ...metrics,
        answer: '42',
        launch: capture.engine.plan,
        checkpoint: await fingerprint(e.model),
      }
    } catch (e) {
      failure = e
      throw e
    } finally {
      try {
        const end = await call('engine.stop', { id })
        check(end.engine.status === 'idle', 'Hub engine did not stop')
      } catch (stopError) {
        if (!failure) throw stopError
        failure.message += '\n' + stopError.message
      } finally {
        if (failure) {
          const tail = await engineTail(isolated.FASTLLM_HUB_HOME, previous).catch(() => '')
          if (tail) failure.message += '\n' + tail
        }
      }
    }
  } finally {
    await hub.close()
  }
}
