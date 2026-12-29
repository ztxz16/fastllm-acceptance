import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { config } from '../src/config.mjs'
import { select } from '../src/schedule.mjs'
import { digest } from '../src/process.mjs'
import { inventory, checkCatalog, checkCoverage, verifyWeights } from '../src/features/catalog.mjs'
import { summarize } from '../src/features/matrix.mjs'
import { prepareEngram } from '../src/features/engram.mjs'
import { validatePlan } from '../src/features/run.mjs'
import { penalties } from '../src/features/penalties.mjs'
import {
  client,
  parseStream,
  parseAnswer,
  toolRoundTrip,
  prefix,
  concurrent,
  vision,
  solidPNG,
  cancelAndRefill,
} from '../src/features/probes.mjs'
import { adaptiveDraft } from '../src/paths.mjs'
import { html } from '../src/report.mjs'

const release = () => config(JSON.parse(readFileSync(new URL('../release.example.json', import.meta.url))))

test('sampling probes detect accepted aliases, silent drops and rejected requests entering generation', async () => {
  const idle = () => ({ active: 0, started: 0 })
  const ok = () => Response.json({ choices: [{ message: {} }], usage: { completion_tokens: 1 } })
  const bad = () => Response.json({ error: { message: 'invalid option' } }, { status: 400 })
  for (const engine of ['fastq4', 'fastdsv41', 'fastnano', 'fastmuse', 'fasthy4flash']) {
    const scaling = ['fastq4', 'fastdsv41'].includes(engine)
    const post = ({ frequency_penalty: f, presence_penalty: p, repetition_penalty: r }) =>
      (f ?? 0) === 0 && (p ?? 0) === 0 && ((r ?? 1) === 1 || (scaling && r === 1.2)) ? ok() : bad()
    const evidence = await penalties(engine, post, idle)
    assert.equal(evidence.scaling, scaling)
    assert.equal(evidence.accepted, scaling ? 3 : 2)
    assert.ok(evidence.rejected >= 13)
    await assert.rejects(penalties(engine, (v) => (v.frequency_penalty === 0.5 ? ok() : post(v)), idle), /400/)
    const broken = (v) => (v.repetition_penalty === 1.2 ? (scaling ? bad() : ok()) : post(v))
    await assert.rejects(penalties(engine, broken, idle))
  }
  let started = 0
  await assert.rejects(penalties('fastq4', bad, () => ({ active: 0, started: started++ })), /reached generation/)
})

test('Hub waits for fresh native counters after rejected requests', async (t) => {
  const hub = { call: async () => ({ key: 'test' }), url: 'http://127.0.0.1/' }
  const api = await client(hub, { id: 'test-model', engine: 'fastnano' })
  let samples = 0
  t.mock.method(globalThis, 'fetch', async (url, options) => {
    assert.equal(options.headers.authorization, 'Bearer test')
    if (url === hub.url + 'v1/metrics') {
      const fresh = ++samples === 3
      return Response.json({
        native_at: fresh ? Date.now() + 1 : 1,
        native: { requests: { active: 0, started: fresh ? 1 : 0 } },
      })
    }
    assert.equal(url, hub.url + 'v1/chat/completions')
    const body = JSON.parse(options.body)
    assert.equal(body.model, 'test-model')
    assert.equal(body.max_tokens, 1)
    return Response.json({ error: { message: 'invalid option' } }, { status: 400 })
  })
  await assert.rejects(api.checkPenalties(), /reached generation/)
  assert.equal(samples, 3)
  assert.equal(api.completed(), 0)
})

async function fixtures(t) {
  const dir = await mkdtemp(join(tmpdir(), 'feature-catalog-'))
  t.after(() => rm(dir, { recursive: true, force: true }))
  const put = (name, value) => writeFile(join(dir, name), JSON.stringify(value))
  const files = []
  for (const name of ['config.json', 'model.safetensors.index.json', 'weights.safetensors']) {
    await writeFile(join(dir, name), 'abc')
    files.push({ name, size: 3, sha256: await digest(join(dir, name)) })
  }
  const cfg = release()
  const catalog = join(dir, 'models.json')
  cfg.features = { catalog, sources: dir }
  cfg.engines[0].model = dir
  const base = {
    name: 'Test <model>',
    id: 'fastq4',
    family: 'qwen4',
    quant: 'NVFP4',
    revision: 'a'.repeat(40),
    files,
  }
  const models = [base, { ...base, id: 'fastq4-fp8', quant: 'FP8', revision: 'b'.repeat(40) }]
  await put('models.json', models)
  await put('plugins.json', [{ engine: 'img', capabilities: ['image.generate'] }])
  await put('drafts.json', [])
  await mkdir(join(dir, 'fastq4'))
  await put('fastq4/acceptance.json', {
    engine: 'fastq4',
    family: 'qwen4',
    models: ['example'],
    features: {},
    targets: { 70: 'volta', 75: 'turing', 80: 'portable', 86: 'portable', 89: 'ada', 120: 'native' },
  })
  return { dir, cfg, models, put }
}
function pass(m) {
  const checks = Object.fromEntries(m.required.map((key) => [key, { status: 'PASS' }]))
  checks.identity.revision = m.revision
  return {
    engine: m.engine,
    name: m.id,
    kind: 'feature',
    status: 'PASS',
    sm: 120,
    data: { checks, loads: [] },
  }
}
test('standalone selection cannot shrink the release gate or load models in quick mode', () => {
  assert.throws(() => select(release(), { release: true, features: true }))
  assert.throws(() => select(release(), { release: true, model: 'fastq4' }))
  assert.throws(() => select(release(), { features: true, model: 'fastq4', engine: 'fastq4' }))
  assert.throws(() => select(release(), { quick: true, features: true }))
  assert.throws(() => select({ ...release(), features: undefined }, { release: true }))
  assert.throws(() => select(release(), { release: true, inventory: true }))
  const c = release()
  assert.equal(select(c, { features: true, model: 'fastq4-fp8' }).mode, 'features')
  assert.deepEqual([c.packages, c.paths, c.pressure], [undefined, [], []])
})
test('engine filtering preserves the inventory and absent manifests remain visible', async (t) => {
  const { cfg, dir } = await fixtures(t)
  const count = cfg.engines.length
  select(cfg, { features: true, engine: 'fastnano' })
  assert.equal(cfg.engines.length, count)
  const view = (await inventory(cfg)).view
  assert.ok(view.models.every((m) => !m.blocked))
  const rows = view.models.map(pass)
  rows[0].sm = 60
  assert.throws(() => checkCoverage(view, rows))
  await rm(join(dir, 'fastq4', 'acceptance.json'))
  const missing = (await inventory(cfg)).view
  assert.ok(missing.models.every((m) => m.blocked))
})
test('two variants share an engine but never their weight location, evidence or passing result', async (t) => {
  const { cfg } = await fixtures(t)
  const { view, items } = await inventory(cfg)
  assert.equal(items[1].path, cfg.engines[0].fp8)
  const rows = view.models.map(pass)
  checkCoverage(view, rows)
  checkCoverage(view, rows.slice(0, 1), 'fastq4')
  for (const invalid of [[], rows.slice(0, 1), [...rows, rows[0]]])
    assert.throws(() => checkCoverage(view, invalid))
  const actual = view.models.map((m) => ({ ...m }))
  checkCatalog(view, actual)
  assert.throws(() => checkCatalog(view, [...actual, { id: 'new-release' }]))
  assert.throws(() => checkCatalog(view, [actual[0], { ...actual[1], revision: 'z' }]))
  rows[0].data.checks.identity.revision = 'old'
  assert.throws(() => checkCoverage(view, rows))
  const matrix = summarize(view, rows)
  assert.equal(matrix.find((x) => x.id === 'fastq4' && x.sm === 120).status, 'STALE')
  assert.equal(matrix.find((x) => x.id === 'fastq4' && x.sm === 75).status, 'UNTESTED')
  assert.equal(matrix.find((x) => x.id === 'fastq4-fp8' && x.sm === 120).status, 'PASS')
  rows[0] = pass(view.models[0])
  delete rows[1].data.checks.tools
  assert.throws(() => checkCoverage(view, rows), /tools/)
})
test('1214 requires a known tokenizer and map before loading, without changing weights', async (t) => {
  const { dir } = await fixtures(t)
  const meta = join(dir, 'engram_meta.json')
  await assert.rejects(prepareEngram(dir, undefined, dir), /缺少 engram_meta/)
  await writeFile(meta, '{}')
  await assert.rejects(prepareEngram(dir, undefined, dir), /配置或词表/)
  assert.equal(readFileSync(meta, 'utf8'), '{}')
})
test('unregistered models stay visible and file mismatches block before launching', async (t) => {
  const { cfg, put, models, dir } = await fixtures(t)
  await put('models.json', [...models, { ...models[0], id: 'future' }])
  const { items } = await inventory(cfg)
  assert.ok(items[2].item.blocked)
  assert.equal((await verifyWeights(items[0])).files, 3)
  await writeFile(join(dir, 'config.json'), 'xyz')
  await assert.rejects(verifyWeights(items[0]), /元数据/)
  await writeFile(join(dir, 'config.json'), 'abc')
  await writeFile(join(dir, 'weights.safetensors'), 'bad-length')
  await assert.rejects(verifyWeights(items[0]), /大小/)
  await put('models.json', [...models, models[0]])
  await assert.rejects(inventory(cfg), /duplicate/)
  models[0].files[0].name = '../file'
  await put('models.json', models)
  await assert.rejects(inventory(cfg), /model file/)
})
test('report separates planned, blocked and measured status and escapes user-provided names', async (t) => {
  const { cfg } = await fixtures(t)
  const { view } = await inventory(cfg)
  const rows = [
    pass(view.models[0]),
    { kind: 'feature', name: 'fastq4-fp8', engine: 'fastq4', sm: 120, status: 'BLOCKED', error: '<script>' },
    {
      kind: 'image',
      engine: 'fastq4',
      sm: 75,
      simulate: true,
      status: 'PASS',
      data: { plans: {}, kernels: [] },
    },
  ]
  const matrix = summarize(view, rows)
  assert.equal(matrix.find((x) => x.sm === 75).evidence, 'planner')
  assert.equal(matrix.find((x) => x.sm === 75).checks.chat, 'UNTESTED')
  assert.equal(matrix.find((x) => x.sm === 120).checks.graph, 'UNTESTED')
  assert.equal(matrix.find((x) => x.sm === 120 && x.id === 'fastq4-fp8').checks.chat, 'BLOCKED')
  const page = html({
    features: view,
    rows: rows.slice(0, 2),
    selection: { mode: 'features' },
    status: 'FAIL',
    errors: [],
    elapsedMs: 1,
  })
  assert.match(page, /阻塞/)
  assert.match(page, /&lt;model&gt;/)
  assert.doesNotMatch(page, /<script>/)
})
test('a plan from a different GPU or a single-slot fallback cannot pass the two-slot test', () => {
  const item = { engine: 'fastq4', family: 'qwen4' }
  const gpu = { sm: 120, index: 3 }
  const plan = {
    context: 4096,
    concurrency: 2,
    prefix_cache: true,
    speculative: 'off',
    mode: 'gpu',
    estimate_mib: { peak: 30000, host: 4096 },
  }
  const p = {
    description: { family: item.family },
    engine: item.engine,
    devices: [3],
    hardware: [{ sm: 120, id: 3 }],
    gpu_mib: 33000,
    host_mib: 64000,
    plans: [plan],
  }
  assert.equal(validatePlan(p, item, gpu, 'parallel'), plan)
  for (const bad of [
    { devices: [0] },
    { gpu_mib: 9000 },
    { plans: [{ ...plan, concurrency: 1 }] },
    { plans: [] },
  ])
    assert.throws(() => validatePlan({ ...p, ...bad }, item, gpu, 'parallel'))
})
test('SSE requires finish, answer content, coherent token counts and terminator', () => {
  const frames = [
    { choices: [{ delta: { content: 'OK' } }] },
    { choices: [{ finish_reason: 'stop' }] },
    { usage: { prompt_tokens: 2, completion_tokens: 1, total_tokens: 3 } },
  ]
  const event = frames.map((x) => 'data: ' + JSON.stringify(x)).join('\r\n')
  const sse = event + '\r\ndata: [DONE]\r\n'
  const r = parseStream(sse)
  assert.equal(parseAnswer(r, 'id').text, 'OK')
  assert.throws(() => parseStream(event))
  assert.throws(() => parseAnswer({ ...r, model: 'other' }, 'id'))
  assert.throws(() => parseAnswer({ ...r, usage: { ...r.usage, total_tokens: 4 } }, 'id'))
  assert.throws(() => parseAnswer(parseStream(sse.replace('"stop"', 'null')), 'id'))
})
test('tools require valid arguments, linked result and a correct answer to a fresh value', async () => {
  const call = {
    type: 'function',
    id: 'local',
    function: { name: 'read_ticket', arguments: '{"ticket":"A17"}' },
  }
  const chat = async (messages) => {
    if (messages.length === 1) return { message: { tool_calls: [call] }, finish: 'tool_calls' }
    const last = messages.at(-1)
    assert.equal(last.tool_call_id, call.id)
    return { text: JSON.parse(last.content).code, finish: 'stop' }
  }
  assert.ok((await toolRoundTrip({ chat }, 'fastq4')).paired)
  call.function.arguments = '{"ticket":"A18"}'
  await assert.rejects(toolRoundTrip({ chat }, 'fastq4'), /arguments/)
})
test('cached, dual stream and visual checks cannot pass on a generic answer', async () => {
  await assert.rejects(
    prefix({ chat: async () => ({ finish: 'stop', text: '7319', input: 300, cached: 0 }) }),
    /hit/,
  )
  await assert.rejects(
    concurrent({ call: async () => ({ active: 2 }), chat: async () => ({ text: '38421 38421' }) }),
    /mixed/,
  )
  await assert.rejects(vision({ chat: async () => ({ text: 'red', finish: 'stop' }) }), /blue/)
  assert.notEqual(solidPNG([0, 0, 255]), solidPNG([255, 0, 0]))
})
test('a cancelled request must release its slot without recording extra successful answers', async () => {
  let failed = 0,
    succeeded = 1
  const api = {
    completed: () => 1,
    call: async () => ({ active: 0 }),
    get: async () => ({
      native: { instance: 'a', requests: { active: 0, failed, succeeded }, tokens: { output: 12 } },
    }),
    chat: async () => ({ finish: 'stop', text: '17' }),
    raw: async (_m, _o, signal) => {
      signal.addEventListener('abort', () => failed++)
      return new Response('data: {}')
    },
  }
  assert.equal((await cancelAndRefill(api)).interrupted, 1)
  const raw = api.raw
  api.raw = async (...args) => {
    succeeded++
    return raw(...args)
  }
  await assert.rejects(cancelAndRefill(api), /accounting/)
})
test('Muse observations distinguish constant width, actual switching and inconsistent totals', () => {
  assert.equal(adaptiveDraft('no counter'), undefined)
  assert.equal(adaptiveDraft('adaptive_draft replays=4/4 candidates 7=4').switched, false)
  assert.deepEqual(adaptiveDraft('adaptive_draft replays=5/6 candidates 0=2 3=1 7=3').candidates, {
    0: 2,
    3: 1,
    7: 3,
  })
  for (const s of ['7=2', '1=4', '7=3 7=1'])
    assert.throws(() => adaptiveDraft('adaptive_draft replays=4/4 candidates ' + s))
})
