import { isDeepStrictEqual } from 'node:util'
import { dirname, join } from 'node:path'
import { realpath, stat } from 'node:fs/promises'
import { check, digest, signal } from '../process.mjs'
import { build } from '../images.mjs'
import { idle } from '../gpu.mjs'
import { poll, withHub } from '../hub.mjs'
import { checkCatalog, checkRequired, profiles, verifyWeights } from './catalog.mjs'
import {
  client,
  shortAnswer,
  multiTurn,
  toolRoundTrip,
  concurrent,
  cancelAndRefill,
  prefix,
  vision,
} from './probes.mjs'

export function validatePlan(p, item, gpu, profile) {
  check(
    p.description?.family === item.family &&
      p.engine === item.engine &&
      p.devices?.length === 1 &&
      p.devices[0] === gpu.index &&
      p.hardware?.length === 1 &&
      p.hardware[0].sm === gpu.sm &&
      p.hardware[0].id === gpu.index,
    'model or device mismatch',
  )
  const plan = p.plans?.[0]
  check(
    plan &&
      ['gpu', 'hybrid'].includes(plan.mode) &&
      plan.estimate_mib?.peak <= p.gpu_mib &&
      plan.estimate_mib.host <= p.host_mib &&
      plan.context > 0 &&
      plan.concurrency > 0,
    'no usable plan within GPU/host budget (GPU ' + p.gpu_mib + ' MiB, short ' + p.gpu_short_mib + ' MiB)',
  )
  for (const [key, value] of Object.entries(profiles[profile])) {
    if (key === 'vision') continue
    if (key === 'offload' && value === 'deny') {
      check(plan.mode === 'gpu', 'plan ignored offload policy')
      continue
    }
    check(plan[key] === (key === 'prefix_cache' ? value === 'on' : value), 'plan ignored ' + key)
  }
  return plan
}

export async function launch(hub, item, gpu, profile, evidence) {
  const { call } = hub,
    id = item.id
  const ticket = await call('engine.plan', { id, options: profiles[profile] })
  const p = await poll(
    () => call('engine.plan.read', { id: ticket.plan_id }),
    (p) => p.status === 'ready',
    60000,
    80,
  )
  const plan = validatePlan(p, item, gpu, profile)
  Object.assign(evidence, { plan, description: p.description })
  const start = Date.now()
  await call('engine.start', { id, plan_id: p.plan_id, candidate: 0 })
  const state = await poll(
    () => call('studio.state', {}),
    (s) => s.engine.status === 'ready',
    360000,
    200,
  )
  check(state.engine.id === id && isDeepStrictEqual(state.engine.plan, plan), 'running plan changed')
  const api = await client(hub, item)
  const caps = await api.get('capabilities')
  check(
    caps.ready &&
      caps.model === id &&
      caps.engine === item.engine &&
      caps.instance &&
      caps.context === plan.context &&
      caps.max_concurrent_requests === plan.concurrency &&
      caps.engine_max_concurrent_requests === plan.concurrency &&
      caps.prefix_cache === plan.prefix_cache &&
      caps.native_protocols?.includes('chat/completions') &&
      caps.stream &&
      caps.telemetry?.native_schema === 1,
    'live capabilities do not match launch',
  )
  if (profile === 'vision') check(caps.image_input, 'vision not enabled')
  Object.assign(evidence, { loadMs: Date.now() - start, caps })
  return api
}

export async function metrics(api, caps) {
  const { native } = await poll(
    () => api.get('metrics'),
    (m) =>
      m.native?.requests?.active === 0 &&
      m.native.requests.succeeded >= api.completed() &&
      m.native.tokens?.output > 0,
    8000,
    120,
  )
  check(
    native.instance === caps.instance &&
      native.model === caps.model &&
      native.engine === caps.engine &&
      native.tokens.cached <= native.tokens.input &&
      native.requests.started === native.requests.succeeded + native.requests.failed &&
      native.requests.succeeded === api.completed() &&
      native.requests.rejected === 0,
    'metrics instance or accounting mismatch',
  )
  return {
    requests: native.requests,
    tokens: native.tokens,
    graph: native.graph,
    speculative: native.speculative,
    batch: native.batch,
  }
}

export async function stop(call, id) {
  await poll(
    () => call('api.state', {}),
    (s) => s.active === 0,
    15000,
    80,
  )
  const state = await call('studio.state', {})
  if (state.engine.id === id) await call('engine.stop', { id })
  await poll(
    () => call('studio.state', {}),
    (s) => s.engine.status === 'idle',
    30000,
    100,
  )
}

export async function engineBinary(cfg, { item, engine, library }, gpu, artifact, data) {
  const exe = artifact ? artifact.program : join(build(cfg, engine, gpu.sm), item.engine)
  if (artifact) check(artifact.manifest === item.manifest, 'source declaration differs from build')
  data.exe = await digest(exe)
  if (library) {
    const local = join(dirname(exe), library)
    const file = (await stat(local, { throwIfNoEntry: false }))?.isFile()
      ? local
      : join(dirname(exe), library.split('/').at(-1))
    data.image = await digest(file)
  }
  if (artifact)
    check(
      artifact.exe === data.exe && artifact.image === (data.image ?? data.exe),
      'candidate binary differs from inspected image',
    )
  return exe
}

export async function exerciseModel(cfg, work, entry, gpu, env, row, view, artifact) {
  const { item, path } = entry
  const { id } = item
  const checks = {},
    loads = []
  row.data = { checks, loads }
  for (const key of item.required) checks[key] = { status: 'UNTESTED' }
  async function record(name, fn) {
    const start = Date.now()
    try {
      const detail = await fn()
      checks[name] = { ...detail, status: 'PASS', ms: Date.now() - start }
      return true
    } catch (error) {
      checks[name] = { status: 'FAIL', error: error.message, ms: Date.now() - start }
      signal.throwIfAborted()
      return false
    }
  }
  if (item.blocked || !item.targets.includes(gpu.sm) || (item.primary && item.primary !== gpu.sm)) {
    row.blocked = item.blocked ?? 'Hub 不支持当前物理 SM'
    throw new Error(row.blocked)
  }
  if (!(await record('identity', () => verifyWeights(entry)))) {
    checks.identity.status = 'BLOCKED'
    row.blocked = checks.identity.error
    throw new Error(row.blocked)
  }
  const exe = await engineBinary(cfg, entry, gpu, artifact, row.data)
  const passed = (k) => checks[k]?.status === 'PASS'
  const connected = {
    id: item.engine,
    modelId: id,
    model: path,
    exe,
    libraryDir: dirname(exe),
    staged: !!artifact,
  }
  async function available() {
    try {
      await idle(gpu, true)
    } catch (err) {
      if (err.message.includes('is occupied')) row.blocked = err.message
      throw err
    }
  }
  async function session(profile) {
    await available()
    const evidence = { profile }
    let stage = profile
    loads.push(evidence)
    try {
      await withHub(cfg, work, gpu, env, connected, async (hub) => {
        const state = await hub.call('studio.state', {})
        checkCatalog(view, state.models)
        const model = state.models.find((m) => m.id === id)
        check(
          model.local &&
            model.status === 'installed' &&
            (await realpath(model.file)) === (await realpath(path)) &&
            (await realpath(state.runtimes[item.engine])) === (await realpath(exe)),
          'Hub did not resolve the requested local model or executable',
        )
        try {
          const api = await launch(hub, item, gpu, profile, evidence)
          const { caps } = evidence
          if (profile === 'auto') {
            checks.auto = { status: 'PASS', mode: evidence.plan.mode }
            checks.start = { status: 'PASS', loadMs: evidence.loadMs }
            await record('penalties', api.checkPenalties)
            await record('chat', () => shortAnswer(api))
            await record('stream', () => multiTurn(api))
            await record('tools', () => toolRoundTrip(api, item.engine))
          }
          if (profile === 'vision') await record('vision', () => vision(api))
          else {
            if (caps.prefix_cache && checks.prefix.status === 'UNTESTED')
              await record('prefix', () => prefix(api))
            if (caps.max_concurrent_requests >= 2 && checks.parallel.status === 'UNTESTED')
              await record('parallel', () => concurrent(api))
            if (profile === 'auto') await record('cancel', () => cancelAndRefill(api))
          }
          stage = 'metrics'
          evidence.metrics = await metrics(api, caps)
          if (profile === 'auto') checks.metrics = { status: 'PASS' }
          stage = 'stop'
        } finally {
          await stop(hub.call, id)
          evidence.stopped = true
        }
      })
      await available()
      evidence.released = true
    } catch (error) {
      evidence.error = error.message
      const key = stage === 'auto' && evidence.plan && !passed('start') ? 'start' : stage
      checks[key] = { status: 'FAIL', error: error.message }
      throw error
    }
  }
  await session('auto')
  if (checks.parallel.status === 'UNTESTED' || checks.prefix.status === 'UNTESTED') await session('parallel')
  if (item.required.includes('vision')) await session('vision')
  checks.stop = { status: 'PASS', loads: loads.length }
  checkRequired(row, item)
  return row.data
}
