import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { mkdtemp, readFile, writeFile, rm, chmod } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { fileURLToPath } from 'node:url'
import { execFile } from 'node:child_process'
import { promisify } from 'node:util'
import { delimiter, join } from 'node:path'
import { config } from '../src/config.mjs'
import { cachedBuild, compilerPath } from '../src/cache.mjs'
import { select, distribute } from '../src/schedule.mjs'
import { checkCoverage, findPackage } from '../src/packages.mjs'
import { sequence, counters } from '../src/paths.mjs'
import { compare } from '../src/baseline.mjs'
const sample = () => config(JSON.parse(readFileSync(new URL('../matrix.example.json', import.meta.url))))

test('compiler cache ignores duplicated PATH entries without losing lookup order', () => {
  const paths = (...dirs) => dirs.join(delimiter)
  assert.equal(compilerPath(paths('cuda', 'node', 'cuda', 'node', 'bin')), paths('cuda', 'node', 'bin'))
  assert.equal(compilerPath(paths('cuda', '', 'bin', 'cuda')), paths('cuda', '', 'bin'))
  assert.notEqual(compilerPath(paths('cuda', 'bin')), compilerPath(paths('bin', 'cuda')))
})
test('release example selects real work and cannot be filtered', () => {
  const cfg = config(JSON.parse(readFileSync(new URL('../release.example.json', import.meta.url))))
  assert.equal(select(cfg, { release: true, baseline: 'previous.json' }).mode, 'release')
  assert.throws(() => select(cfg, { release: true, sm: '120' }))
})

test(
  'model staging reuses an intact copy and rejects a changed destination',
  { skip: process.platform !== 'linux' },
  async (t) => {
    const dir = await mkdtemp(join(tmpdir(), 'qa-models-'))
    t.after(() => rm(dir, { recursive: true, force: true }))
    const source = join(await mkdtemp(join(dir, 'original-')), 'model.gguf')
    const input = join(dir, 'config.json')
    await writeFile(source, 'test-only')
    await writeFile(
      input,
      JSON.stringify({
        schema: 1,
        runtime: 'r',
        images: 'i',
        engines: [{ id: 'fastnano', model: source, targets: [120] }],
      }),
    )
    const stage = async (n) => {
      const out = join(dir, 'out-' + n + '.json')
      const { stdout } = await promisify(execFile)(process.execPath, [
        fileURLToPath(new URL('../stage-models.mjs', import.meta.url)),
        '--engine',
        'fastnano',
        '--config',
        input,
        '--root',
        join(dir, 'cache'),
        '--out',
        out,
      ])
      return { stdout, path: JSON.parse(await readFile(out, 'utf8')).engines[0].model }
    }
    const first = await stage(1)
    assert.notEqual(first.path, source)
    assert.match((await stage(2)).stdout, /Staging 0 of 1/)
    await writeFile(first.path, 'modified')
    await assert.rejects(stage(3), /staged model modified/)
    assert.equal(await readFile(source, 'utf8'), 'test-only')
    await writeFile(source, 'new-version')
    assert.notEqual((await stage(4)).path, first.path)
  },
)
test('quick checks and release gates cannot be confused', () => {
  const cfg = sample()
  assert.throws(() => select(cfg, { release: true, quick: true }))
  assert.throws(() => select(cfg, { release: true }))
  assert.throws(() => select(cfg, { quick: true, baseline: 'old' }))
  const sel = select(cfg, { quick: true, engine: 'fastq4', sm: '75' })
  assert.equal(sel.mode, 'quick')
  assert.equal(cfg.engines.length, 1)
  assert.deepEqual(cfg.engines[0].targets, [75])
  assert.deepEqual([cfg.paths, cfg.pressure, cfg.compute], [[], [], []])
  assert.throws(() => select(sample(), { engine: 'fastq4', sm: '60' }))
})
test('extra GPUs are explicit and unique', () => {
  assert.throws(() => config({ schema: 1, runtime: 'r', gpu: 0, workers: [0], compute: [75] }))
  const jobs = [{ kind: 'bench' }, { kind: 'plan' }, { kind: 'bench' }, { kind: 'paths' }]
  const lanes = distribute(jobs, 2)
  assert.deepEqual(new Set(lanes.flat()), new Set(jobs))
  assert.ok(lanes.every((l) => l.filter((t) => t.kind === 'bench').length === 1))
})
test('reject wrong or duplicate package targets', () => {
  const p = {
    id: 'fastq4-linux-x86_64-sm120',
    kind: 'engine',
    target: { os: 'linux', arch: 'x86_64', backend: 'cuda', sm: 120 },
  }
  assert.equal(findPackage({ packages: [p] }, 'fastq4', 120), p)
  assert.throws(() => findPackage({ packages: [p, p] }, 'fastq4', 120))
  assert.throws(() => findPackage({ packages: [p] }, 'fastq4', 75))
  const plan = [{ engine: 'fastq4', sm: 120 }]
  checkCoverage({ packages: [p, { kind: 'runtime' }] }, plan)
  assert.throws(() => checkCoverage({ packages: [p, { ...p, id: 'new-engine' }] }, plan), /untested/)
})
const evidence = {
  schema: 1,
  graph: { eligible: 2, replays: 2, unreplayed: 0, recapture: 0, rows: { 4: { replays: 2, unreplayed: 0 } } },
  gdn: { eligible: 30, fused: 30, split: 0, partial: 0, verify_fused: 60, verify_split: 0, decode_split: 0 },
  moe: {
    eligible: 12,
    grouped: 12,
    batched: 10,
    mmq: 2,
    indexed: 0,
    per_expert: 0,
    streamed: 0,
    ungrouped: 0,
  },
  kv: { borrow_bytes: 32, return_bytes: 32 },
}
const encode = (e) => 'FLRT_PATHS ' + JSON.stringify(e)
test('every required path must have eligible work and consistent totals', () => {
  const text = encode(evidence)
  const rules = ['replay', 'gdn', 'moe', 'kv']
  assert.deepEqual(counters(text, rules), evidence)
  assert.throws(() => counters(text + '\n' + text, rules))
  assert.throws(() => counters(text, ['iq3']))
  for (const change of [
    (e) => e.graph.rows[4].replays--,
    (e) => e.graph.recapture++,
    (e) => e.gdn.fused--,
    (e) => e.moe.per_expert++,
    (e) => (e.kv.return_bytes = 0),
  ]) {
    const e = structuredClone(evidence)
    change(e)
    assert.throws(() => counters(encode(e), rules))
  }
})
test('streamed MoE is distinct from grouped execution', () => {
  const text = encode({
    ...evidence,
    moe: {
      eligible: 20,
      streamed: 20,
      indexed: 0,
      per_expert: 0,
      grouped: 0,
      batched: 0,
      mmq: 0,
      ungrouped: 20,
    },
  })
  assert.throws(() => counters(text, ['moe']))
  assert.equal(counters(text, ['streamed']).moe.streamed, 20)
})
test('prefix checks both actual hits and exact greedy token IDs', () => {
  const cold = 'fastq4 run=1 batch=1 input=160 cached=0 output=2'
  const hot = 'fastq4 run=2 batch=1 input=160 cached=160 output=2'
  assert.equal(counters([encode(evidence), cold, hot].join('\n'), ['prefix']).prefix.cached, 160)
  assert.throws(() =>
    counters([encode(evidence), cold, hot.replace('cached=160', 'cached=0')].join('\n'), ['prefix']),
  )
  assert.equal(sequence('31 32\n31 32', 2, true), sequence('31 32', 2, false))
  assert.throws(() => sequence('31 32\n31 33', 2, true))
})
test('legacy benchmark SM inferred only from recorded physical GPU', () => {
  const b = {
    schema: 'fastllm.acceptance.v1',
    status: 'PASS',
    released: true,
    gpu: { sm: 120, name: 'card', driver: '580', totalMiB: 72000 },
    rows: [
      {
        kind: 'bench',
        engine: 'fastq4',
        status: 'PASS',
        freeMiB: 16384,
        data: {
          mode: 'hybrid',
          precision: 'auto',
          memory: 'strict',
          options: {},
          launch: {},
          answer: '42',
          checkpoint: 'model',
          rounds: [{ tokens: 100 }],
          decode: 100,
        },
      },
    ],
  }
  const r = structuredClone(b)
  r.rows[0].sm = 120
  compare(r, b, 10)
  r.rows[0].sm = 89
  assert.throws(() => compare(r, b, 10))
})
test(
  'build cache reuses only matching intact products',
  { skip: process.platform === 'win32' },
  async (t) => {
    const dir = await mkdtemp(join(tmpdir(), 'qa-cache-'))
    t.after(() => rm(dir, { recursive: true, force: true }))
    const bin = join(dir, 'probe')
    const create = async () => {
      await writeFile(bin, 'ok')
      await chmod(bin, 0o700)
    }
    assert.equal(await cachedBuild(dir, 'a', bin, create), false)
    assert.equal(await cachedBuild(dir, 'a', bin, create), true)
    await writeFile(join(dir, 'v1', 'a', 'probe'), 'tampered')
    assert.equal(await cachedBuild(dir, 'a', bin, create), false)
    assert.equal(await readFile(bin, 'utf8'), 'ok')
    assert.equal(await cachedBuild(dir, 'b', bin, create), false)
  },
)
