import test from 'node:test'
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { existsSync, mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { basename, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const source = fileURLToPath(new URL('./offline-penalties.cpp', import.meta.url))
const root = resolve(process.env.FASTLLM_ENGINE_ROOT ?? fileURLToPath(new URL('../../', import.meta.url)))
const cxx = process.env.CXX || (process.platform === 'win32' ? 'cl.exe' : 'c++')
const msvc = /^(cl|clang-cl)(\.exe)?$/i.test(basename(cxx))

for (const engine of ['fastdsv41', 'fasthy4flash']) {
  const hy = engine === 'fasthy4flash'
  const repo = join(root, engine)
  test(engine + ' offline JSONL penalty semantics', (t) => {
    const dir = mkdtempSync(join(tmpdir(), 'sampling-'))
    t.after(() => rmSync(dir, { recursive: true, force: true }))
    const bin = join(dir, process.platform === 'win32' ? 'check.exe' : 'check')
    const json = join(repo, 'engine/third_party/json11')
    const includes = [join(repo, 'app'), ...(hy ? [join(repo, 'src'), join(repo, 'include')] : [json])]
    if (hy && process.env.RAPIDJSON_INCLUDE) includes.push(resolve(process.env.RAPIDJSON_INCLUDE))
    assert.ok(existsSync(join(repo, 'app', hy ? 'chat.h' : 'sampling.h')), 'missing parser in ' + repo)
    execFileSync(cxx, [
      ...(msvc ? ['/nologo', '/std:c++17', '/EHsc', '/utf-8', '/Fe' + bin] : ['-std=c++17', '-o', bin]),
      ...includes.map((path) => (msvc ? '/I' : '-I') + path),
      ...(hy ? [msvc ? '/DTEST_HY4' : '-DTEST_HY4'] : [join(json, 'json11.cpp')]),
      source,
    ], { cwd: dir, windowsHide: true })

    const fallback = hy ? 1 : 1.1
    const cases = [
      [{}, fallback],
      [{ frequency_penalty: null, presence_penalty: null, repetition_penalty: null }, fallback],
      [{ frequency_penalty: 0, presence_penalty: 0 }, fallback],
      [{ repetition_penalty: 1 }, 1],
      [{ frequency_penalty: 0.2 }, null],
      [{ frequency_penalty: 0.5, repetition_penalty: 1 }, null],
      [{ frequency_penalty: -0.5 }, null],
      [{ frequency_penalty: '0' }, null],
      [{ presence_penalty: 0.5 }, null],
      [{ presence_penalty: false }, null],
      ...[0, -1, 1e-60, 1e60, '1'].map((repetition_penalty) => [{ repetition_penalty }, null]),
      ...[0.8, 1.2, 10].map((v) => [{ frequency_penalty: 0, repetition_penalty: v }, hy ? null : v]),
      [{ repetition_penalty: 11 }, null],
      [{ repetition_penalty: 1.00000001 }, hy ? null : 1.00000001],
    ]
    const input = cases.map(([fields]) => JSON.stringify({ prompt: 'Hello', ...fields })).join('\n') + '\n'
    const lines = execFileSync(bin, { input, encoding: 'utf8', windowsHide: true }).trim().split(/\r?\n/)
    assert.equal(lines.length, cases.length)
    for (const [i, [fields, value]] of cases.entries()) {
      if (value === null) assert.match(lines[i], /^error .*(penalty|numeric sampling value)/i, JSON.stringify(fields))
      else assert.equal(Number(lines[i]), value, JSON.stringify(fields))
    }
  })
}
