import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import Ajv from 'ajv'
import { fromHub } from './checkout.mjs'
const {
  assess,
  compareEngine,
  compareVersions,
  differences,
  shareCandidates,
  models,
  parseShare,
  shareCode,
  shareBase,
  planChanges,
  withNodeEstimate,
} = await import(fromHub('ui/share.ts'))

const read = (file) => JSON.parse(readFileSync(fromHub(file), 'utf8'))
const valid = new Ajv().compile(read('spec/request.v1.schema.json'))
const catalog = read('src/studio/models.json')
const bundles = read('src/studio/bundles.json')
const drafts = [
  ...read('src/studio/drafts.json'),
  ...bundles.filter((m) => m.module || m.id === 'muse-1.5-dflash2'),
]
const engine = {
  qwen4: 'fastq4',
  hy_v4_flash: 'fasthy4flash',
  nemo_nano: 'fastnano',
  deepseek_v41: 'fastdsv41',
  muse_glimmer: 'fastmuse',
}
const published = [...catalog, ...bundles].filter(
  (m) =>
    engine[m.family] &&
    !m.module &&
    !m.download_only &&
    !m.id.startsWith('muse-30b-') &&
    !['fastmuse', 'fastq4-bf16', 'muse-1.5-dflash2'].includes(m.id) &&
    ![m.id, m.repo, m.file].some((v) => /(^|[/_.-])ninfer([/_.-]|$)/i.test(v)),
)
function sample(id, plan = {}, options = {}) {
  const m = { ...catalog.find((m) => m.id === id), engine: models[id][2], managed: true }
  const e = {
    id,
    context: 8192,
    concurrency: 2,
    prefix_cache: true,
    options: { devices: [6, 7], ...options },
    plan: {
      chunk: 4096,
      draft_tokens: 0,
      speculative: 'off',
      kv: 'fp16',
      memory: 'strict',
      precision: 'auto',
      mode: 'gpu',
      parallel: 'single',
      estimate_mib: { peak: 29500, host: 3072 },
      ...plan,
    },
  }
  return shareCode(m, e)
}
test('only backfill short single-stream GPU estimates and recheck the actual node capacity', () => {
  const s = parseShare(sample('fastq4', {}, { devices: [6] }))
  const fit = { level: 'gpu', full_gpu_mib: 29500, host_mib: 3072 }
  const old = { ...s, peak: 0, host: 0, options: { ...s.options, concurrency: 1 } }
  const plan = withNodeEstimate(old, fit)
  assert.equal(plan.peak, 29500)
  assert.equal(plan.host, 3072)
  assert.equal(plan.code, old.code)
  assert.equal(old.peak, 0)
  assert.match(assess(plan, { gpus: [{ available: 20000 }], host_mib: 8000 })[0], /每卡预算差/)
  assert.equal(withNodeEstimate(old, { ...fit, level: 'hybrid' }), old)
  for (const skip of [
    s,
    { ...old, cards: 2 },
    { ...old, mode: 'hybrid' },
    ...[{ concurrency: 2 }, { context: 16384 }, { speculative: 'mtp' }, { gpu_mib: 16000 }].map((v) => ({
      ...old,
      options: { ...old.options, ...v },
    })),
  ])
    assert.equal(withNodeEstimate(skip, fit), skip)
})
test('bundled community configurations map to Hub models and portable setup requests', async () => {
  const { readCatalog, aggregate } = await import(fromHub('vendor/fastllm-bench/core/catalog.js'))
  const entries = aggregate(readCatalog(read('vendor/fastllm-bench/catalog.json'), false))
  assert.ok(entries.length > 0)
  for (const e of entries) {
    const model = published.find((m) => m.id === e.s.id)
    assert.ok(model, 'Not a published launchable model: ' + e.s.id)
    assert.equal(model.quant, e.quant)
    assert.equal(engine[model.family], e.s.options.engine)
    assert.equal(e.s.revision, model.revision, 'Stale model revision: ' + model.id)
    assert.notEqual(e.origin, 'local')
    const s = withNodeEstimate(e.s, { level: 'gpu', full_gpu_mib: 65536, host_mib: 4096 })
    const { options, mode, draft, peak, host } = s
    const shared = { options, mode, draft, peak, host }
    shared.revision = s.revision
    if (options.speculative === 'dflash2' || s.draftRevision) {
      const module = drafts.find(
        (d) => d.revision === s.draftRevision && d.family === model.family &&
          (!model.id.startsWith('muse-1.5-') || d.id.startsWith('muse-1.5-')),
      )
      assert.ok(module, 'Missing or outdated draft: ' + model.id)
      if (['muse-1.5-int4', 'muse-1.5-nvfp4'].includes(model.id))
        assert.equal(module.id, model.id + '-assistant')
      shared.draft_revision = s.draftRevision
    }
    const params = { id: s.id, ticket: 'preview', shared }
    assert.ok(
      valid({ version: 1, request_id: 'preview', method: 'setup.begin', params }),
      s.id + ' ' + JSON.stringify(valid.errors?.slice(-3)),
    )
  }
})
test('portable launch codes use only catalog models and satisfy Launch v1', () => {
  for (const [id, plan, options] of [
    ['fastq4', { speculative: 'mtp', draft_tokens: 3, threshold: '0.2', precision: 'w4a4' }],
    [
      'fastq4-fp8',
      { speculative: 'dflash2', draft_tokens: 7, parallel: 'tp', memory: 'pooled', precision: 'fp8' },
    ],
    [
      'fastmuse',
      { speculative: 'dflash2', draft_tokens: 7, kv: 'bf16', precision: 'fp8' },
      { draft_tokens: 7 },
    ],
    [
      'fastnano',
      { kv: 'native', parallel: 'pp', mode: 'hybrid' },
      { gpu_mib: 16384, threads: 32, offload: 'allow' },
    ],
    ['fastdsv41', { speculative: 'dspark', draft_tokens: 7, kv: 'fp4', resident: 2048 }, { engram: 'cpu' }],
  ]) {
    const code = sample(id, plan, options)
    const s = parseShare('  ' + shareBase + code + '\n')
    assert.equal(s.id, id)
    assert.equal(s.revision, catalog.find((m) => m.id === id).revision)
    assert.equal(s.options.devices, undefined)
    assert.equal(s.options.draft_tokens, plan.draft_tokens ?? 0)
    assert.equal(s.options.kv, plan.kv === 'native' ? undefined : (plan.kv ?? 'fp16'))
    for (const [k, v] of Object.entries(options ?? {})) assert.equal(s.options[k], v)
    assert.ok(
      valid({ version: 1, request_id: 'import', method: 'engine.plan', params: { id, options: s.options } }),
    )
  }
})
test('FLH1 remains readable across updates and omits physical GPU identifiers', () => {
  const code = 'FLH1-fastq4.0.1.0.1.0.1.1.0.0.0.35s.1.35s.3.0.0.0.0.mxm.2dc.0.local.1pbip2r'
  const s = parseShare(code)
  assert.equal(s.revision, null)
  assert.equal(s.options.context, 4096)
  assert.equal(s.options.speculative, 'mtp')
  assert.equal(s.options.kv, 'fp16')
  assert.equal(s.options.memory, 'strict')
  assert.equal(s.peak, 29722)
  assert.equal(s.host, 3072)
  const m = { id: s.id, engine: 'fastq4', local: true, quant: 'NVFP4' }
  const e = {
    ...s.options,
    prefix_cache: true,
    options: { devices: [7] },
    plan: {
      ...s.options,
      mode: 'gpu',
      parallel: 'single',
      precision: 'auto',
      estimate_mib: { peak: s.peak, host: s.host },
    },
  }
  const compact = shareCode(m, e)
  assert.equal(compact, 'FLH2-cQzKwafQEY2TuR5Qzakt3fx6EX4XGXD13Dmcs')
  assert.match(compact, /^FLH2-[a-zA-Z0-9]+$/)
  assert.ok(compact.length < code.length)
  assert.equal(shareCode(m, { ...e, options: { devices: [2] } }), compact)
  assert.deepEqual(parseShare(compact), { ...s, code: compact })
  for (const revision of ['0'.repeat(40), 'f'.repeat(40)]) {
    const pinned = shareCode({ ...m, local: false, managed: true, revision }, e)
    assert.deepEqual(parseShare(pinned), { ...s, revision, code: pinned })
  }
})
test('reject corrupted, non-canonical, foreign, unknown or out-of-bounds configuration', () => {
  const code = sample('fastq4')
  for (const invalid of [
    code + '0',
    code.slice(0, -1),
    code.replace('FLH2', 'FLH3'),
    code.slice(0, 8) + (code[8] === 'A' ? 'B' : 'A') + code.slice(9),
    shareBase + code + '?id=1',
    'https://evil.invalid/#' + code,
    'fastllm-hub serve qwen4',
    'x'.repeat(257),
    {},
    null,
  ])
    assert.equal(parseShare(invalid), null)
  assert.equal(sample('fastq4', { resident: 8193 }), null)
  assert.equal(sample('fastq4', { chunk: 1 }), null)
  assert.equal(sample('fastq4', { threshold: '0.3' }), null)
  assert.equal(sample('fastq4', { speculative: 'new' }), null)
  assert.equal(sample('fastq4', {}, { gpu_mib: 1048577 }), null)
  assert.equal(shareCode({ id: 'constructor' }, { plan: {} }), null)
})
test('Muse preserves dynamic lookahead separately from its ceiling', () => {
  const plan = { speculative: 'dflash2', draft_tokens: 7, kv: 'bf16', precision: 'fp8' }
  const auto = parseShare(sample('fastmuse', plan, { draft_tokens: 0 }))
  assert.equal(auto.options.draft_tokens, 0)
  assert.equal(auto.draft, 7)
  assert.equal(auto.options.speculative, 'dflash2')
  assert.equal(sample('fastmuse', plan), null)
  const resolved = {
    ...auto.options,
    ...plan,
    prefix_cache: true,
    mode: 'gpu',
    parallel: 'single',
    threshold: 'auto',
  }
  assert.deepEqual(planChanges(auto, resolved, 1, auto.options), [])
  assert.deepEqual(planChanges(auto, resolved, 1, { ...auto.options, draft_tokens: 7 }), ['动态选宽'])
})
test('capacity is per GPU and preliminary checks include missing drafts and local changes', () => {
  const shared = parseShare(
    sample('fastq4', { speculative: 'dflash2', draft_tokens: 7, parallel: 'tp', memory: 'pooled' }),
  )
  const node = { gpus: [{ available: 40000 }, { available: 28000 }], host_mib: 2048, dflash: false }
  assert.match(assess(shared, node).join(), /DFlash2.*每卡.*主存/)
  assert.match(assess(shared, { ...node, gpus: [node.gpus[0]] }).join(), /2 张/)
  assert.deepEqual(assess(shared, { gpus: [node.gpus[0], node.gpus[0]], host_mib: 4096, dflash: true }), [])
  const p = { ...shared.options, prefix_cache: true, mode: 'hybrid', parallel: 'single' }
  assert.deepEqual(planChanges(shared, p, 1, shared.options), ['显卡数量', '全显存 / 混推'])
})

test('share codes cover the Hub text catalog, activation options, managed drafts and source commits', () => {
  assert.ok(published.length >= 48)
  const build = { version: '0.1.2', source: 'b'.repeat(40) }
  for (const m of published) {
    const kind = engine[m.family]
    const muse = kind === 'fastmuse'
    const vision = m.id === 'fasthy4flash'
    const dfly = kind === 'fasthy4flash' && !vision
    const code = shareCode(
      { ...m, engine: kind, managed: true },
      {
        context: 131072,
        concurrency: 1,
        prefix_cache: !vision,
        options: { draft_tokens: 0, vision: vision ? 'on' : 'off' },
        build: { engine: build, draft_revision: muse ? 'e'.repeat(40) : null },
        plan: {
          speculative: muse ? 'dflash2' : dfly ? 'dfly' : 'off',
          draft_tokens: muse ? 7 : dfly ? 4 : 0,
          chunk: 4096,
          mode: 'gpu',
          parallel: 'single',
          kv: 'fp16',
          memory: 'strict',
          precision: muse && m.quant.startsWith('GGUF') ? 'a8' : 'auto',
          estimate_mib: { peak: 30000, host: 8192 },
        },
      },
    )
    assert.ok(code, m.id)
    const s = parseShare(code)
    assert.equal(s.id, m.id)
    assert.equal(s.options.engine, kind)
    assert.equal(s.options.vision, vision ? 'on' : 'off')
    assert.equal(s.draftRevision, muse ? 'e'.repeat(40) : null)
    const { options, mode, draft, peak, host } = s
    const shared = { options, mode, draft, peak, host, revision: s.revision }
    if (s.draftRevision) shared.draft_revision = s.draftRevision
    assert.ok(
      valid({
        version: 1,
        request_id: 'preview',
        method: 'setup.begin',
        params: { id: s.id, ticket: 'preview', shared },
      }),
      m.id + JSON.stringify(valid.errors?.slice(-3)),
    )
    assert.equal(compareEngine(s, build).state, 'same')
    assert.equal(compareEngine(s, { ...build, version: '0.2.0' }).state, 'different')
    assert.equal(compareEngine(s, { ...build, source: 'c'.repeat(40) }).state, 'different')
    assert.equal(compareEngine(s, null).state, 'unknown')
  }
})

test('local suggestions never relax memory caps or change model and activation precision', () => {
  const s = parseShare(
    sample(
      'fastq4',
      {
        speculative: 'dflash2',
        draft_tokens: 7,
        parallel: 'tp',
        precision: 'w4a8',
      },
      { gpu_mib: 32768, host_mib: 16384, offload: 'deny' },
    ),
  )
  const trials = shareCandidates(s, true)
  assert.equal(trials.length, 2)
  for (const { original, options, single } of trials) {
    assert.ok(!original)
    for (const k of ['engine', 'gpu_mib', 'host_mib', 'offload', 'precision'])
      assert.equal(options[k], s.options[k])
    assert.equal(options.speculative, 'off')
    assert.ok(
      valid({ version: 1, request_id: 'plan', method: 'engine.plan', params: { id: s.id, options, single } }),
    )
  }
  const p = {
    ...s.options,
    draft_tokens: 0,
    speculative: 'off',
    context: 4096,
    prefix_cache: true,
    mode: 'gpu',
    parallel: 'single',
  }
  const changes = differences(s, p, 1, trials[1].options)
  assert.ok(changes.some(([k, a, b]) => k === '上下文' && a === '8192' && b === '4096'))
  assert.ok(changes.some(([k, a, b]) => k === '显卡数量' && a === '2 张' && b === '1 张'))
  assert.ok(changes.some(([k, a, b]) => k === '推测解码' && a === 'dflash2' && b === '关闭'))
})

test('upgrade hints compare release versions and never order source commit IDs', () => {
  const build = { version: '0.10.0', source: 'a'.repeat(40) }
  const s = { ...parseShare(sample('fastq4')), engineBuild: build }
  const compare = (version) => compareEngine(s, { ...build, version })
  assert.equal(compare('0.9.9').order, 1)
  assert.equal(compare('0.10.0-rc.5').order, 1)
  assert.equal(compare('1.0.0').order, -1)
  assert.equal(compareEngine(s, { ...build, source: 'b'.repeat(40) }).order, 0)
  assert.equal(compareEngine(s, { version: '0.9.0' }).order, 1)
  assert.equal(compareEngine(s, { version: build.version }).state, 'unknown')
  assert.equal(compareEngine(parseShare(sample('fastq4')), build).order, undefined)
  assert.equal(compareVersions('0.10.0-rc.10', '0.10.0-rc.2'), 1)
  assert.equal(compareVersions('0.10.0-alpha.1', '0.10.0-alpha'), 1)
  assert.equal(compareVersions('0.10.0-1', '0.10.0-beta'), -1)
  for (const bad of ['0.10', '0.10.0-01', '0.10.0-rc..1', '00.10.0', 'invalid']) {
    assert.equal(compare(bad).state, 'unknown')
  }
})
