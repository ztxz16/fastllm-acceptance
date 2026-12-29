// Explicit cross-repository gate. No GPU, model weights or installed Studio needed.
import assert from 'node:assert/strict'
import test from 'node:test'
import { readFileSync } from 'node:fs'
import { createServer } from 'node:http'
import { once } from 'node:events'
import { join, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { fromHub, hubRoot } from './checkout.mjs'

const root = resolve(process.env.FASTLLM_MEDIA_ROOT || join(hubRoot, '..'))
const read = (path) => JSON.parse(readFileSync(path, 'utf8'))
const catalog = read(fromHub('src/studio/plugins.json'))
const manifests = catalog.map(({ engine, capabilities }) => {
  assert.match(engine, /^fast[a-z0-9]+$/)
  const m = read(join(root, engine, 'plugin.json'))
  assert.deepEqual(m, { schema: 1, engine, capabilities })
  return m
})
const plugin = (path) => import(pathToFileURL(join(root, 'fastplugin', path)))
const { registry } = await plugin('tools/registry.mjs')
const { session } = await plugin('runtime/session.mjs')
const allow = [...new Set(manifests.flatMap((m) => m.capabilities))]
const bindings = { 'image.generate': 'fastqwenimage', 'image.edit': 'fasth3image',
  'video.generate': 'fasth3', 'video.animate': 'fasth3' }

test('Hub media entries match the five native manifests and FastPlugin grants', () => {
  assert.equal(manifests.length, 5)
  assert.equal(registry(manifests, []).size, 0)
  assert.throws(() => registry(manifests, allow), /Choose a provider/)
  const routes = registry(manifests, allow, bindings)
  assert.deepEqual(Object.fromEntries(routes), {
    ...bindings,
    'world.create': 'fastnomas',
    'world.move': 'fastnomas',
  })
  const alt = registry(manifests, allow, { ...bindings, 'video.generate': 'fastmagi2', 'video.animate': 'fastmagi2' })
  assert.equal(alt.get('video.animate'), 'fastmagi2')
  const adapter = read(fromHub('src/studio/agents.json')).find((a) => a.id === 'fastagent')
  assert.ok(adapter.fastplugin.includes(adapter.versions[0][0]), 'recommended Studio must support media')
  assert.ok(!adapter.fastplugin.includes('0.1.1'), 'legacy Studio has no media adapter')
  for (const v of adapter.fastplugin) {
    assert.ok(adapter.versions.some(([version]) => version === v))
    assert.equal(adapter.files[v].length, 2)
  }
  const studio = readFileSync(join(root, 'fastagent/studio/src/plugin.rs'), 'utf8')
  for (const key of ['FASTPLUGIN_NODE', 'FASTPLUGIN_CLI', 'FASTPLUGIN_CONFIG'])
    assert.ok(studio.includes(key))
})

test('FastPlugin discovers only authorized tools on loopback without generating media', async (t) => {
  const engines = []
  const requests = []
  for (const m of manifests) {
    const server = createServer((req, res) => {
      requests.push(req.method + ' ' + req.url)
      res.setHeader('Content-Type', 'application/json')
      res.end(JSON.stringify(req.url === '/health' ? { status: m.engine === 'fastmagi2' ? 'ok' : 'ready' } : m))
    }).listen(0, '127.0.0.1')
    t.after(() => {
      server.closeAllConnections()
      server.close()
    })
    await once(server, 'listening')
    engines.push({ engine: m.engine, endpoint: 'http://127.0.0.1:' + server.address().port })
  }
  const api = await session({ engines, allow, bindings }, undefined)
  t.after(() => api.close())
  assert.deepEqual(
    api.tools().map((t) => t.name),
    allow.map((op) => op.replace('.', '_')).sort(),
  )
  const limited = await session({ engines, allow: ['world.create'] }, undefined)
  t.after(() => limited.close())
  assert.deepEqual(
    limited.tools().map((t) => t.name),
    ['world_create'],
  )
  assert.equal(requests.length, engines.length * 4)
  assert.ok(requests.every((r) => r === 'GET /health' || r === 'GET /v1/plugin'))
})
