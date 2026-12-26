import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import Ajv from 'ajv'
import { fromHub } from './checkout.mjs'
const { assess, models, parseShare, shareCode, shareBase, planChanges, withNodeEstimate } = await import(
  fromHub('ui/share.ts')
)

const read = (file) => JSON.parse(readFileSync(fromHub(file), 'utf8'))
const valid = new Ajv().compile(read('spec/request.v1.schema.json'))
const catalog = read('src/studio/models.json')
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
    const model = catalog.find((m) => m.id === e.s.id)
    assert.equal(model.quant, e.quant)
    assert.notEqual(e.origin, 'local')
    const s = withNodeEstimate(e.s, { level: 'gpu', full_gpu_mib: 65536, host_mib: 4096 })
    const { options, mode, draft, peak, host } = s
    const shared = { options, mode, draft, peak, host }
    if (s.revision) shared.revision = s.revision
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
