import test from 'node:test'
import assert from 'node:assert/strict'
import { mkdtemp, writeFile, rm, access } from 'node:fs/promises'
import { spawnSync } from 'node:child_process'
import { readFileSync } from 'node:fs'
import { config } from '../src/config.mjs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fresh } from '../src/l1/build.mjs'
import { numericCases, parseNumeric, unitRows } from '../src/l1/suite.mjs'
import { select } from '../src/schedule.mjs'
import { html } from '../src/report.mjs'

const sample = () => ({
  engines: ['fastq4', 'fastnano', 'fastmuse', 'fastdsv41'].map((id) => ({
    id,
    targets: [75, 120],
    model: 'local',
  })),
  pressure: [],
  paths: [{ id: 'fastq4' }],
  packages: { upgrade: 'fastq4' },
  features: { catalog: 'models.json', sources: '..', peer: 3 },
  gpu: 1,
  workers: [3],
  compute: [75, 120],
})
test('quick, focused and release modes select the intended evidence', () => {
  const c = sample()
  assert.equal(select(c, { quick: true }).l1, true)
  assert.deepEqual(c.workers, [])
  assert.equal(c.paths.length, 0)
  for (const v of [{ lite: true }, { engine: 'fastnano' }, { sm: '75' }])
    assert.equal(select(sample(), { quick: true, ...v }).l1, false)
  const single = sample()
  assert.equal(select(single, { l1: true, engine: 'fastmuse' }).mode, 'quick')
  assert.deepEqual(
    single.engines.map((t) => t.id),
    ['fastmuse'],
  )
  const all = config(JSON.parse(readFileSync(new URL('../release.example.json', import.meta.url))))
  all.workers = [3]
  assert.equal(select(all, { release: true, baseline: 'previous.json' }).l1, true)
  assert.deepEqual(all.workers, [3])
  for (const v of [{ lite: true }, { lite: true, quick: true, l1: true }, { l1: true, release: true }])
    assert.throws(() => select(sample(), v))
})
test('one Runtime suite per matrix and a distinct identity for each engine test', () => {
  const rows = unitRows(sample(), (kind, t) => ({ kind, ...t }))
  assert.equal(rows.length, 17)
  assert.equal(rows.filter((t) => t.engine === 'runtime').length, 3)
  assert.equal(rows.filter((t) => t.device === 'GPU').length, 6)
  assert.equal(new Set(rows.map((t) => t.engine + '/' + t.name)).size, rows.length)
  assert.throws(() => unitRows({ engines: [{ id: 'unknown' }] }, () => {}))
  const hy = unitRows({ engines: [{ id: 'fasthy4flash' }] }, (kind, t) => ({ kind, ...t }))
  assert.ok(hy.some(t => t.name === 'launch_test' && t.device === 'CPU'))
  assert.ok(hy.some(t => t.name === 'grouped_test' && t.device === 'GPU'))
})
const graph = 'graph=Kernel nodes=1 '
function proof(id) {
  if (id === 'strict-replay') return graph.repeat(8) + 'sealed=1 replays=19 denied=0'
  if (id === 'sparse-kv') return graph + 'hits=6 misses=7 evictions=3'
  if (id === 'gdn-prefill') return graph + 'q=0 k=0 kBeta=0 vBeta=0 g=0 history=0'
  if (id.startsWith('gdn-'))
    return graph + ('y=0 s=0 ' + (id === 'gdn-1' ? '' : 'prefix=0 ')).repeat(2).trim()
  if (id.startsWith('moe-')) return (id.includes('iq3') ? graph : '') + 'y=2.5e-5'
  if (id.startsWith('indexed-')) return graph + 'y=0 zero=0'
  if (id.startsWith('attention-')) return graph + 'softmax=0'
  return graph.trim()
}
test('numeric evidence must include every width, both repeats, eight sealed graphs and finite values', () => {
  const log = numericCases.map((id) => id + ' ' + proof(id) + ' PASS').join('\n') + '\nL1_DONE\n'
  const cases = parseNumeric(log)
  assert.equal(Object.keys(cases).length, 36)
  for (const bad of [
    log + log,
    log.replace('gdn-3 ', 'missing '),
    log.replace('L1_DONE', ''),
    log.replace('prefix=0', 'prefix=NaN'),
    log.replace('y=0', ''),
    log.replace('zero=0', 'zero=0.01'),
    log.replace('denied=0', 'denied=1'),
    log.replace('nodes=1', 'nodes=0'),
    log.replace('hits=6', 'hits=1'),
    log.replace(graph.repeat(8), graph.repeat(7)),
  ])
    assert.throws(() => parseNumeric(bad))
  const out = html({
    selection: { l1: true, mode: 'quick' },
    status: 'PASS',
    errors: [],
    rows: [
      { kind: 'unit', engine: 'fastq4', name: 'numeric', status: 'PASS', label: '<bad>', data: { cases } },
    ],
  })
  for (const word of ['36 例', '2.50e-5', '&lt;bad&gt;', '封存后 0 次拦截'])
    assert.ok(out.includes(word), word)
  assert.ok(!out.includes('<bad>'))
})
test(
  'freshness rejects stale outputs without building them',
  {
    skip: process.platform !== 'linux' || spawnSync('ninja', ['--version']).status !== 0,
  },
  async (t) => {
    for (const ready of [false, true]) {
      const dir = await mkdtemp(join(tmpdir(), 'acceptance-ninja-'))
      t.after(() => rm(dir, { recursive: true, force: true }))
      await writeFile(
        join(dir, 'build.ninja'),
        'build build.ninja: phony\nrule copy\n  command = cp $in $out\nbuild app: copy input\n',
      )
      await writeFile(join(dir, 'input'), 'content')
      if (ready) assert.equal(spawnSync('ninja', ['app'], { cwd: dir }).status, 0)
      const job = fresh({ engine: 'app', dir, ninja: true, sm: 120 }, dir)
      if (ready) assert.equal(await job, true)
      else {
        await assert.rejects(job, /outdated build/)
        await assert.rejects(access(join(dir, 'app')), { code: 'ENOENT' })
      }
    }
  },
)
