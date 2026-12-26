import test from 'node:test'
import assert from 'node:assert/strict'
import { fromHub } from './checkout.mjs'
const { matchesModel, modelLabel, summarize } = await import(fromHub('ui/metrics.ts'))
test('local Hy4.1 models retain searchable aliases without catalog descriptions', () => {
  const local = { engine: 'fasthy4flash', name: 'local-01', quant: 'GGUF', file: '/models/local-01' }
  for (const query of ['混元', ' 腾讯混元 ', 'Hunyuan', 'hy4.1 flash', 'gguf', 'local-01'])
    assert.ok(matchesModel(local, query))
  assert.ok(!matchesModel({ ...local, engine: 'fastq4' }, '混元'))
})
test('model labels distinguish mounted engines with the same file format', () => {
  for (const id of ['fastnano', 'fastdsv41', 'fastmuse', 'fasthy4flash']) {
    assert.equal(modelLabel({ id, local: true, quant: 'Safetensors' }), id)
  }
  assert.equal(modelLabel({ id: 'fastq4-fp8', quant: 'FP8' }), 'FP8')
  assert.equal(modelLabel(undefined), undefined)
})
test('aggregate durations are weighted, cached tokens excluded, peak uses sufficient output', () => {
  const summary = summarize([
    { prompt: 100, cached: 20, tokens: 21, first_us: 100000, decode_us: 200000 },
    { prompt: 200, cached: 0, tokens: 16, first_us: 400000, decode_us: 100000 },
    { prompt: 100, cached: 100, tokens: 2, first_us: 30000, decode_us: 2000 },
    { prompt: 25, cached: 25, tokens: 1, first_us: 10000, decode_us: 0 },
  ])
  assert.equal(summary.prefill, 560)
  assert.equal(summary.decode, 36e6 / 302000)
  assert.equal(summary.peak, 150)
  assert.equal(summary.ttft, 135)
  assert.equal(summary.rows.at(-1).decode, null)
  assert.equal(summary.rows.at(-1).prefill, null)
})
test('empty and tiny samples cannot produce peaks or invented numbers', () => {
  for (const k of ['peak', 'ttft', 'decode', 'prefill']) assert.equal(summarize([])[k], null)
  assert.equal(summarize([{ prompt: 70, cached: 0, tokens: 10, first_us: 1000, decode_us: 100 }]).peak, null)
})

test('non-streamed usage and errors do not skew throughput or percentiles', () => {
  const rows = [
    { status: 200, prompt: 101, cached: 1, tokens: 11, first_us: 10000, decode_us: 20000 },
    { status: 200, prompt: 200, cached: 0, tokens: 20, first_us: 30000, decode_us: 0 },
    { status: 200, prompt: 900, cached: 0, tokens: 50, first_us: 0, decode_us: 0 },
    { status: 499, prompt: 999, cached: 0, tokens: 999, first_us: 1, decode_us: 1 },
    { status: 502, prompt: 42, cached: 0, tokens: 999, first_us: 1, decode_us: 1 },
  ]
  const m = summarize(rows)
  assert.equal(m.ttft, 20)
  assert.equal(m.p50, 10)
  assert.equal(m.p95, 30)
  assert.equal(m.input, 1201)
  assert.equal(m.output, 81)
  assert.equal(m.prefill, 7500)
  assert.equal(m.decode, 500)
  assert.equal(m.rows.length, 3)
  assert.equal(m.rows.at(-1).first, null)
  assert.equal(m.peak, null)
})
