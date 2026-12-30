import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import Ajv from 'ajv'
import { fromHub } from './checkout.mjs'

const json = (p) => JSON.parse(readFileSync(fromHub(p), 'utf8'))
const ajv = new Ajv()
const catalog = ajv.compile(json('spec/catalog.v1.schema.json'))
const request = ajv.compile(json('spec/request.v1.schema.json'))
const { launchFlags, nextTitle } = await import(fromHub('ui/launchResources.ts'))

test('launch entries use the model name and preserve manual resource and sampling overrides', () => {
  const name = 'Qwen4 35B A3B · NVFP4'
  assert.equal(nextTitle(name, []), name)
  assert.equal(nextTitle(name, [name, name + ' 2']), name + ' 3')
  assert.equal(nextTitle(name + ' 副本', [name]), name + ' 副本')
  assert.equal(launchFlags({ devices: [], profile: 'auto', context: 0, gpu_mib: 0 }), '')
  assert.equal(
    launchFlags({ context: 131072, devices: [4, 5], gpu_mib: 33000, host_mib: 49152, threshold: '0' }),
    '--context 128K\n--devices 4,5\n--gpu-memory 33000\n--host-memory 48G\n--threshold 0',
  )
  assert.equal(launchFlags({ devices: [0], generate_only: true, parallel: null }), '--devices 0\n--generate-only on')
})

test('manual flags share only Launch v1 settings across local model locations', () => {
  const opts = { context: 131072, resident: 16384, threshold: '0', speculative: 'mtp' }
  const expected = '--context 128K\n--resident 16K\n--threshold 0\n--speculative mtp'
  for (const path of ['/data/models/q4', 'D:\\Models\\Qwen 4']) {
    assert.equal(launchFlags({ ...opts, path, id: 'local-42', port: 1234, api_key: 'secret', engine: path }), expected)
    assert.equal(launchFlags({ path, generate_only: true, vae_precision: 'fp16' }), '--generate-only on\n--vae-precision fp16')
  }
  const { launchOptions, mediaEntry } = json('spec/request.v1.schema.json').definitions
  for (const rules of [launchOptions.properties, mediaEntry.properties.options.properties]) {
    for (const [key, rule] of Object.entries(rules)) {
      const samples = rule.enum?.filter((s) => s && s !== 'auto') ?? [key === 'devices' ? [0] : 1]
      for (const sample of samples) assert.ok(launchFlags({ [key]: sample }), key)
    }
  }
})

test('agent tasks accept catalog IDs and text only', () => {
  const valid = (method, params) => request({ version: 1, request_id: 'agent-test', method, params })
  const adapters = json('src/studio/agents.json')
  assert.deepEqual(
    adapters.map((a) => a.id),
    ['fastagent', 'codex', 'dsh', 'opencode'],
  )
  assert.ok(valid('agent.state', {}))
  assert.ok(valid('agent.web.open', { model: 'fastq4', version: '0.3.0-rc.4' }))
  assert.ok(!valid('agent.web.open', { model: 'fastq4', version: '0.3.0-rc.4', port: 1234 }))
  assert.ok(valid('agent.web.close', { id: 'test' }))
  assert.ok(valid('agent.cancel', { id: 'job-1' }))
  assert.ok(valid('agent.read', { id: 'job-1' }))
  for (const a of adapters) {
    for (const [version, hash] of a.versions) {
      assert.match(hash, a.id === 'fastagent' ? /^[0-9a-f]{64}$/ : /^sha512-[A-Za-z0-9+/]{86}==$/)
      const choice = { agent: a.id, version }
      assert.ok(valid('agent.install', choice))
      assert.ok(valid('agent.select', choice))
      assert.ok(!valid('agent.install', { ...choice, url: 'other' }))
      const run = { ...choice, model: 'fastq4', prompt: 'review' }
      if (a.id === 'fastagent') {
        assert.equal(a.files[version].length, 2)
        for (const file of a.files[version]) assert.match(file, /^[0-9a-f]{64}$/)
        assert.ok(valid('agent.web.open', { ...choice, model: 'fastq4' }))
        assert.ok(!valid('agent.run', run))
        continue
      }
      assert.ok(valid('agent.run', run))
      const thread = '01a2a234-28bb-7ae1-8175-6715fafcab21'
      assert.equal(valid('agent.run', { ...run, thread }), a.id === 'codex')
      assert.ok(!valid('agent.run', { ...run, thread, history: [{ user: 'one', assistant: 'two' }] }))
      assert.ok(!valid('agent.run', { ...run, thread: 'other' }))
      assert.ok(valid('agent.run', { ...run, history: [{ user: 'first', assistant: 'answer' }] }))
      assert.ok(!valid('agent.run', { ...run, history: [{ system: 'bad', assistant: 'answer' }] }))
      for (const extra of [{ agent: 'other' }, { prompt: ' ' }, { cwd: 'src' }, { args: [] }]) {
        assert.ok(!valid('agent.run', { ...run, ...extra }))
      }
    }
  }
})

test('video generation accepts bounded frames and private clip IDs only', () => {
  const valid = (method, params) => request({ version: 1, request_id: 'video', method, params })
  const id = 'deadbeef-0000-4000-8000-111111111111'
  const job = { id: 'launch-local', prompt: 'lake', width: 832, height: 480, frames: 124, steps: 6 }
  assert.ok(valid('workbench.generate', job))
  assert.ok(valid('workbench.generate', { ...job, first: '/9j/2Q==', seed: 0, frames: 345 }))
  for (const extra of [{ url: 'http://example.org' }, { prompt: '  ' }, { first: '/tmp/file' },
    { width: 641 }, { frames: 120 }, { seed: -1 }, { steps: 101 }, { key: 'abc' }]) {
    assert.ok(!valid('workbench.generate', { ...job, ...extra }))
  }
  const still = { id: job.id, prompt: job.prompt, width: 512, height: 512, steps: 6 }
  const magi = { ...still, width: 1280, height: 720, seconds: 5, fps: 12.5 }
  assert.ok(valid('workbench.generate', still))
  assert.ok(valid('workbench.generate', magi))
  assert.ok(!valid('workbench.generate', { ...magi, frames: 124 }))
  assert.ok(!valid('workbench.generate', { ...magi, last: '/9j/2Q==' }))
  assert.ok(!valid('workbench.generate', { ...magi, fps: 24 }))
  const world = { id: job.id, cursor: id }
  assert.ok(valid('workbench.move', { ...world, action: 'forward' }))
  assert.ok(!valid('workbench.move', world))
  assert.ok(!valid('workbench.move', { ...world, action: 'exit' }))
  assert.ok(!valid('workbench.release', { ...world, action: 'forward' }))
  assert.ok(valid('workbench.release', world))
  assert.ok(valid('workbench.list', {}))
  for (const method of ['workbench.read', 'workbench.cancel', 'workbench.remove']) {
    const opts = method === 'workbench.read' ? { offset: 0 } : {}
    assert.ok(valid(method, { id, ...opts }))
    assert.ok(!valid(method, { id: '../file', ...opts }))
  }
  assert.ok(!valid('workbench.read', { id, offset: -1 }))
})

test('local model, engine and chat controls share the v1 envelope', () => {
  const valid = (method, params) => request({ version: 1, request_id: 'studio', method, params })
  const id = 'fastq4'
  assert.ok(valid('studio.state', {}))
  for (const m of ['model.advice', 'model.recheck']) {
    assert.ok(valid(m, {}))
    assert.ok(!valid(m, { path: '/tmp' }))
  }
  const setup = { id, ticket: 'verified-plan', storage: 'default' }
  assert.ok(valid('setup.begin', setup))
  const options = {
    engine: 'fastq4',
    speculative: 'off',
    draft_tokens: 0,
    context: 4096,
    chunk: 256,
    concurrency: 1,
    prefix_cache: 'on',
  }
  const shared = { mode: 'gpu', draft: 0, peak: 12288, host: 100, options }
  assert.ok(valid('setup.begin', { ...setup, shared }))
  for (const extra of [{ devices: [1] }, { args: 'custom' }, { context: 1 }, { path: '/tmp' }])
    assert.ok(!valid('setup.begin', { ...setup, shared: { ...shared, options: { ...options, ...extra } } }))
  assert.ok(!valid('setup.begin', { id }))
  assert.ok(!valid('setup.begin', { ...setup, package: 'other' }))
  assert.ok(!valid('setup.begin', { ...setup, storage: '../tmp' }))
  assert.ok(valid('setup.cancel', { id: 'setup-token' }))
  assert.ok(valid('metrics.recent', {}))
  for (const m of ['api.state', 'api.rotate', 'api.key']) assert.ok(valid(m, {}))
  assert.ok(valid('api.configure', { enabled: true }))
  assert.ok(!valid('api.configure', { enabled: true, url: 'other' }))
  assert.ok(valid('bench.run', { id: 'fastq4' }))
  assert.ok(valid('bench.run', { id: 'fastq4', instance: 'caa88d6e-77a9-4f36-a2af-0094c51b84b7' }))
  assert.ok(!valid('bench.run', { id: 'fastq4', instance: {} }))
  assert.ok(!valid('chat.cancel', { id: 'other', instance: 'wrong' }))
  assert.ok(!valid('bench.run', { id: 'fastq4', prompt: 'other' }))
  assert.ok(!valid('engine.start', { id, context: 4096, cpu: true }))
  for (const method of [
    'model.preflight',
    'model.download',
    'model.pause',
    'model.resume',
    'model.cancel',
    'model.prioritize',
    'engine.stop',
    'chat.read',
    'chat.cancel',
  ]) {
    assert.ok(valid(method, { id }))
    assert.ok(!valid(method, { id, path: 'other' }))
  }
  for (const method of [
    'storage.scan',
    'storage.results',
    'storage.default',
    'storage.import',
    'storage.detach',
    'storage.remove',
  ]) {
    assert.ok(valid(method, { id }))
    assert.ok(!valid(method, { id, path: '/unlisted' }))
  }
  const bundle = { id, revision: 'a'.repeat(40), storage: 'default', draft_revision: 'b'.repeat(40) }
  assert.ok(valid('model.install', bundle))
  assert.ok(!valid('model.install', { ...bundle, storage: '../tmp' }))
  assert.ok(!valid('model.install', { ...bundle, draft_revision: 'master' }))
  assert.ok(!valid('model.repair', bundle))
  for (const method of ['model.install', 'model.repair']) {
    const revision = 'a'.repeat(40)
    assert.ok(valid(method, { id, revision }))
    assert.ok(!valid(method, { id }))
    assert.ok(!valid(method, { id, revision: 'main' }))
    assert.ok(!valid(method, { id, revision, url: 'https://example.org' }))
  }
  assert.ok(valid('engine.start', { id, context: 4096 }))
  assert.ok(valid('preset.list', {}))
  assert.ok(valid('preset.list', { id }))
  assert.ok(valid('launch.parse', { id, text: '--context 128K --devices 0,1' }))
  assert.ok(!valid('launch.parse', { id, text: 'x'.repeat(4097) }))
  assert.ok(!valid('launch.parse', { id, text: '', program: 'custom' }))
  const preset = { id, name: '16 GiB 混推', options: { context: 65536, gpu_mib: 16384, concurrency: 2 } }
  assert.ok(valid('preset.save', preset))
  assert.ok(valid('preset.save', { ...preset, previous: 'A' }))
  assert.ok(valid('preset.save', { ...preset, instance: 'live' }))
  assert.ok(valid('preset.save', { ...preset, replace: true }))
  assert.ok(valid('preset.delete', { id, name: preset.name }))
  assert.ok(!valid('preset.delete', preset))
  assert.ok(!valid('preset.save', { ...preset, name: '' }))
  assert.ok(valid('engine.plan', { id }))
  assert.ok(valid('node.doctor', { id: 'fasthy4flash' }))
  assert.ok(
    valid('engine.plan', {
      id: 'fasthy4flash',
      options: { engine: 'fasthy4flash', speculative: 'dfly', draft_tokens: 4, kv: 'fp4', vision: 'off' },
    }),
  )
  assert.ok(!valid('engine.plan', { id, options: { vision: 'yes' } }))
  assert.ok(
    valid('engine.plan', {
      id: 'fastmuse',
      options: { engine: 'fastmuse', kv: 'bf16', precision: 'fp8', speculative: 'dflash2', draft_tokens: 7 },
    }),
  )
  assert.ok(
    valid('engine.plan', {
      id,
      options: {
        profile: 'agent',
        context: 262144,
        concurrency: 2,
        devices: [6, 7],
        threshold: '0.2',
        speculative: 'mtp',
      },
    }),
  )
  for (const options of [
    { args: ['--port'] },
    { context: 1 },
    { devices: [2, 2] },
    { parallel: 'dp' },
    { sm: 120 },
    { concurrency: 129 },
    { offload: 'true' },
  ]) {
    assert.ok(!valid('engine.plan', { id, options }))
    assert.ok(!valid('preset.save', { ...preset, options }))
  }
  assert.ok(valid('engine.plan.read', { id: 'preview' }))
  assert.ok(valid('engine.start', { id, plan_id: 'preview', candidate: 0 }))
  assert.ok(!valid('engine.start', { id, plan_id: 'preview', candidate: 3 }))
  assert.ok(!valid('engine.start', { id, plan_id: 'preview', candidate: 0, context: 4096 }))
  assert.ok(!valid('engine.start', { id, context: 0 }))
  const turn = { id, messages: [{ role: 'user', content: '你好' }], temperature: 0, max_tokens: 32 }
  assert.ok(valid('chat.send', turn))
  assert.ok(valid('chat.send', { ...turn, max_tokens: 16384 }))
  assert.ok(valid('chat.send', { ...turn, max_tokens: 65536, top_k: 0 }))
  assert.ok(!valid('chat.send', { ...turn, max_tokens: 65537 }))
  assert.ok(!valid('chat.send', { ...turn, messages: [] }))
  assert.ok(!valid('chat.send', { ...turn, temperature: 3 }))
})

test('v1 fixture catalog validates and rejects bad shapes', () => {
  const feed = json('examples/catalog.json')
  assert.ok(catalog(feed), JSON.stringify(catalog.errors))
  assert.ok(!catalog({ ...feed, schema: 2 }))
  const asset = { bytes: 42, sha256: 'a'.repeat(64) }
  assert.ok(catalog({ ...feed, downloads: { 'client.zip': asset } }))
  assert.ok(!catalog({ ...feed, downloads: { '../client.zip': asset } }))
  feed.packages[0].files[0].file = '../lib.so'
  assert.ok(!catalog(feed))
})
test('engine repository can deliver an individual package', () => {
  const feed = json('examples/catalog.json')
  const replacement = json('examples/fastq4-next.json')
  const i = feed.packages.findIndex((p) => p.id === replacement.id)
  assert.ok(i >= 0)
  feed.packages[i] = replacement
  assert.ok(catalog(feed), JSON.stringify(catalog.errors))
})
test('planner fixtures and extension requests validate', () => {
  for (const path of ['device', 'device-sm75']) {
    const device = json('examples/' + path + '.json')
    assert.ok(
      request({
        version: 1,
        request_id: 'r1',
        method: 'update.plan',
        params: { device, selected: ['fastnano'] },
      }),
    )
  }
  for (const path of ['agent', 'cua']) {
    const example = json('examples/' + path + '.json')
    assert.ok(request(example), JSON.stringify(request.errors))
    example.params.execute = true
    assert.ok(!request(example))
  }
})
test('unknown tools and incorrect approval types fail closed', () => {
  const msg = {
    version: 1,
    request_id: 'r2',
    method: 'approval.decide',
    params: { job_id: 'a', approval_id: 'b', allow: false },
  }
  assert.ok(request(msg))
  assert.ok(!request({ ...msg, method: 'cua.execute' }))
  msg.params.allow = 'false'
  assert.ok(!request(msg))
})
