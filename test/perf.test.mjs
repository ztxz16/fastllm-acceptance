import test from 'node:test'
import assert from 'node:assert/strict'
import { parseCase, parsePerf, suites, workload } from '../src/perf/cases.mjs'
import { applyProof, comparePerf } from '../src/perf/run.mjs'
import { recipe } from '../src/perf/build.mjs'
import { html } from '../src/report.mjs'
import { select } from '../src/schedule.mjs'

const engine = 'fastdsv41'
const spec = suites(engine)
function fixture(time = 10) {
  const values = Array(11).fill(time).join(' ')
  return (
    [4, 8, 16]
      .map((n) => 'QA_PERF mxfp4-' + n + ' 120 8 1 0 0 86/120/GateMmaBatch,86/120/DownMmaBatch ' + values)
      .join('\n') + '\nQA_DONE'
  )
}
const read = (str) => parsePerf(str, engine, 86, 120)
function matrix(time) {
  const cases = read(fixture(time))
  for (const c of cases) applyProof(c, { HMMA: 32 })
  return {
    schema: 'fastllm.acceptance.v1',
    released: true,
    selection: { mode: 'perf' },
    errors: [],
    workload,
    status: 'PASS',
    gpu: { driver: 'test', name: 'GPU', sm: 120, totalMiB: 4096, index: 1 },
    rows: [
      {
        engine,
        kind: 'perf',
        expected: 3,
        gpu: 1,
        simulate: true,
        sm: 86,
        toolkit: '13.5',
        status: 'PASS',
        data: { cases, sha256: 'a'.repeat(64) },
      },
    ],
  }
}

test('perf checks can target one virtual branch without native L1 or model loads', () => {
  const sample = () => ({
    engines: [{ id: engine, targets: [75, 86, 120] }],
    pressure: [{}],
    paths: [{}],
    compute: [120],
    gpu: 1,
    packages: {},
  })
  const cfg = sample()
  assert.equal(select(cfg, { perf: true, engine, sm: '86' }).mode, 'perf')
  assert.deepEqual(cfg.engines[0].targets, [86])
  assert.deepEqual(cfg.pressure, [])
  assert.deepEqual(cfg.paths, [])
  assert.ok(!cfg.packages)
  for (const opt of ['lite', 'quick', 'l1', 'release'])
    assert.throws(() => select(sample(), { perf: true, [opt]: true }))
  assert.throws(() => select(sample(), { perf: true, sm: '70' }))
  assert.deepEqual(
    ['fastq4', 'fastnano', 'fastmuse', engine].map((e) => suites(e).length),
    [25, 3, 8, 3],
  )
})
test('build recipe keeps the requested virtual target and rejects mismatched or ambiguous images', () => {
  const db = [{ file: '/s/a.cu', command: 'nvcc -arch=sm_86 -o a.o -c /s/a.cu' }]
  assert.deepEqual(recipe(db, '/s/a.cu', 86, 120).args, ['--generate-code=arch=compute_86,code=sm_120'])
  assert.throws(() => recipe(db, '/s/a.cu', 75, 120))
  const inconsistent = [
    { file: '/s/a.cu', command: 'nvcc --generate-code=arch=compute_75,code=sm_86 -o a.o -c /s/a.cu' },
  ]
  assert.throws(() => recipe(inconsistent, '/s/a.cu', 86, 120), /inconsistent/)
  db[0].command += ' -arch=sm_120'
  assert.throws(() => recipe(db, '/s/a.cu', 86, 120))
})
test('graph evidence rejects wrong compute, GPU, shape, count or invalid samples', () => {
  const s = fixture()
  for (const invalid of [
    s.replace('86/120', '75/120'),
    s.replace('86/120', '86/86'),
    s.replace('mxfp4-8', 'mxfp4-4'),
    s.replace(' 10', ' NaN'),
    s.replace(' 10', ''),
    s.replace('QA_DONE', ''),
    s.replace('QA_DONE', 'QA_ROUND unknown 1 2 3\nQA_DONE'),
    s.replace('QA_DONE', 'QA_ROUND mxfp4-4 1 NaN 3\nQA_DONE'),
    s.split('\n').slice(1).join('\n'),
  ])
    assert.throws(() => read(invalid))
  for (const invalid of [
    s.replace('DownMmaBatch', 'DownReuse'),
    s.replace('GateMmaBatch', 'GateMmaBatch,86/120/extra'),
    s.replace('1 0 0', '1 1 0'),
  ]) {
    const c = read(invalid)[0]
    assert.equal(c.level, 0)
    assert.ok(c.issues.length)
  }
  const c = read(s)[0]
  assert.equal(c.level, 3)
  assert.equal(c.expected, 4)
  applyProof(c, { HMMA: 0 })
  assert.ok(c.issues.length)
  assert.equal(c.level, 3)
  const good = read(s)[0]
  applyProof(good, { HMMA: 4 })
  assert.equal(good.level, 4)
  assert.equal(spec[0].smRule(75).asm, undefined)
})
test('GGUF precision comes from the selected expert or projection template', () => {
  function checkGraph(engine, id, names) {
    const input = suites(engine).find((t) => t.id === id)
    const graph = names.map((n) => '86/120/' + n).join(',')
    return parseCase([120, 8, 1, 0, 0, graph, ...Array(11).fill(10)], input, 86, 120, []).issues
  }
  const kernels = [
    'KBatchPrepareSharedDown',
    'KBatchGroupedGateQuantIL9ggml_type18E',
    'KBatchGroupedDownIL9ggml_type18E',
    'Q8Reduce',
  ]
  assert.deepEqual(checkGraph('fastq4', 'moe-iq3-2', kernels), [])
  kernels[1] = kernels[1].replace('18E', '12E')
  assert.deepEqual(checkGraph('fastq4', 'moe-iq3-2', kernels), ['精度不匹配'])
  assert.deepEqual(checkGraph('fastmuse', 'iq3-256', ['4tileILNS_4gguf4TypeE12E']), ['精度不匹配'])
})
test('baseline checks every graph, samples, calibration, device and instruction evidence', (t) => {
  const same = matrix(11)
  comparePerf(same, matrix(10), 10)
  assert.equal(same.rows[0].status, 'PASS')
  assert.equal(same.rows[0].data.cases[0].baseUs, 10)
  const slow = matrix(11.1)
  t.mock.method(console, 'error', () => {})
  comparePerf(slow, matrix(10), 10)
  assert.equal(slow.rows[0].status, 'FAIL')
  assert.match(slow.rows[0].error, /延迟/)
  for (const mutate of [
    (r) => (r.gpu.sm = 90),
    (r) => (r.gpu.driver = 'different'),
    (r) => (r.released = false),
    (r) => (r.status = 'FAIL'),
    (r, t) => (t.toolkit = 'other'),
    (r, t) => delete t.data.sha256,
    (r, t) => t.data.cases.pop(),
    (r, t, c) => (c.id = 'mxfp4-16'),
    (r, t, c) => (c.us = 2),
    (r, t, c) => (c.samples.length = 4),
    (r, t, c) => (c.instructions = {}),
    (r, t, c) => (c.kernels[0].symbol = 'fallback'),
    (r, t, c) => (c.level = 3),
    (r, t, c) => (c.launches = 1),
  ]) {
    const base = matrix()
    mutate(base, base.rows[0], base.rows[0].data.cases[0])
    assert.throws(() => comparePerf(matrix(), base, 10))
  }
})
test('offline heatmap distinguishes simulation and escapes labels and kernel symbols', () => {
  const r = matrix()
  const c = r.rows[0].data.cases[0]
  c.label = '</template><img src=x>'
  c.kernels[0].symbol = '<script>alert(1)</script>'
  const page = html(r)
  assert.match(page, /SM86 模拟/)
  assert.match(page, /F4 · 2 K/)
  assert.match(page, /HMMA × 32/)
  assert.match(page, /&lt;script&gt;alert/)
  assert.doesNotMatch(page, /<img src=x>|<script>alert/)
  delete r.rows[0].data
  assert.match(html(r), /暂无测量数据/)
})
