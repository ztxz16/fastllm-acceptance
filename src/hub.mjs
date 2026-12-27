import { mkdtemp, open, readFile, readdir, stat } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import { join } from 'node:path'
import { setTimeout as sleep } from 'node:timers/promises'
import { measure as measureRound, summarizeBench, workload } from '../vendor/fastllm-bench/core/metrics.js'
import { check, exec, start, digest, signal } from './process.mjs'
import { build, libraryEnv } from './images.mjs'

const options = { context: 4096, concurrency: 1, speculative: 'off' }
// Cheap checkpoint identity for repeat runs on one host, not a weight checksum.
export async function fingerprint(model) {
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
export function measure(capture, id) {
  const { engine, rounds } = capture
  check(
    capture.schema === 'fastllm.capture.v1' &&
      engine?.id === id &&
      engine.context === options.context &&
      engine.concurrency === options.concurrency &&
      Array.isArray(rounds) &&
      rounds.length === workload.rounds,
    'invalid Hub capture',
  )
  const measured = rounds.map(measureRound)
  const { decode, ttft } = summarizeBench(measured)
  // The release baseline requires a cold first request, even when a user report would be valid.
  check(measured[0].cached === 0, 'first prompt already cached')
  return { rounds, decode, ttft, firstPromptRate: measured[0].prefill }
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

export async function poll(read, ready, ms, interval = 300) {
  const end = Date.now() + ms
  while (Date.now() < end) {
    signal.throwIfAborted()
    const s = await read()
    check(!s.error && s.status !== 'failed' && s.engine?.status !== 'failed', s.error || 'Hub task failed')
    if (ready(s)) return s
    await sleep(interval)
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
async function engineTail(home, previous, fromStart = false) {
  const file = (await readdir(home)).find((f) => /^engine-\d+\.log$/.test(f) && !previous.has(f))
  if (!file) return ''
  const handle = await open(join(home, file))
  try {
    const { size } = await handle.stat()
    const length = fromStart ? 16384 : 2000
    const { buffer, bytesRead } = await handle.read(Buffer.alloc(length), 0, length, fromStart ? 0 : Math.max(0, size - length))
    return buffer.toString('utf8', 0, bytesRead).trim()
  } finally {
    await handle.close()
  }
}

export function hybridEvidence(log, budget) {
  const row = log.match(/^fastq4 auto device=(mapped-host|hybrid) free=(\d+) target=(\d+) .* experts=(\d+) /m)
  check(row && +row[3] > 0 && +row[3] <= budget && +row[4] > 0, 'missing FastQ4 hybrid placement evidence')
  return { device: row[1], freeMiB: +row[2], targetMiB: +row[3], expertsMiB: +row[4] }
}

export async function withHub(
  cfg,
  work,
  live,
  env,
  { id, modelId = id, model, exe, managedHome, libraryDir, staged },
  run,
) {
  const key = 'FASTLLM_HUB_' + id.toUpperCase()
  const dir = { fastq4: 'QWEN4', 'fastq4-fp8': 'QWEN4_FP8' }[modelId] ?? modelId.toUpperCase()
  const isolated = {
    ...env,
    ...(managedHome ? {} : { ...libraryEnv(cfg, live.sm), [key]: exe }),
    FASTLLM_HUB_HOME: managedHome ?? (await mkdtemp(join(work, 'hub-'))),
    ['FASTLLM_HUB_' + dir + '_DIR']: model,
  }
  if (libraryDir)
    isolated.LD_LIBRARY_PATH = staged
      ? libraryDir
      : [libraryDir, isolated.LD_LIBRARY_PATH ?? process.env.LD_LIBRARY_PATH].filter(Boolean).join(':')
  const hub = start(cfg.hub, ['serve', '0'], {
    env: isolated,
    clean: !!managedHome || staged,
    timeout: 560000,
  })
  try {
    const url = await hub.ready(/http:\/\/127\.0\.0\.1:\d+\//)
    async function call(method, params = {}, cancel) {
      const res = await fetch(url + 'api/v1', {
        method: 'POST',
        headers: { Origin: url.slice(0, -1), 'X-FastLLM-Hub': '1', 'Content-Type': 'application/json' },
        body: JSON.stringify({ version: 1, request_id: 'qa', method, params }),
        redirect: 'error',
        signal: AbortSignal.any([signal, AbortSignal.timeout(30000), ...(cancel ? [cancel] : [])]),
      })
      const data = await res.json()
      check(res.ok && data.result && !data.error, method + ' ' + JSON.stringify(data.error ?? res.status))
      return data.result
    }
    return await run({ call, url, home: isolated.FASTLLM_HUB_HOME, isolated })
  } finally {
    await hub.close()
  }
}

export async function exercise(cfg, work, item, live, env, artifact, managedHome) {
  const { id, action, expect } = item
  const e = cfg.engines.find((e) => e.id === id)
  const { exe } = await verifiedEngine(cfg, id, live.sm, artifact)
  return withHub(
    cfg,
    work,
    live,
    env,
    { id, exe, managedHome, model: e.model },
    async ({ call, url, isolated }) => {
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
        const placement = id === 'fastq4' && expect === 'hybrid'
          ? hybridEvidence(await engineTail(isolated.FASTLLM_HUB_HOME, previous, true), result.budgetMiB)
          : undefined
        return {
          ...result,
          placement,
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
          if (!failure || (await call('studio.state')).engine.id === id) {
            const end = await call('engine.stop', { id })
            check(end.engine.status === 'idle', 'Hub engine did not stop')
          }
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
    },
  )
}
