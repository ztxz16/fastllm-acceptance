// Opt-in Linux release check with local model and media fixtures.
import assert from 'node:assert/strict'
import { spawn, execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { once } from 'node:events'
import { copyFile, mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { createServer } from 'node:http'
import { tmpdir } from 'node:os'
import { basename, join, resolve } from 'node:path'
import { createInterface } from 'node:readline'
import { setTimeout as pause } from 'node:timers/promises'
import { crc32, deflateSync } from 'node:zlib'

const [hub, cli, current, previous] = process.argv.slice(2).map((p) => resolve(p))
assert.ok(
  current && process.platform === 'linux' && process.getuid() !== 0,
  'Run as a regular Linux user: node hub/fastagent-package.mjs HUB FASTPLUGIN_CLI CURRENT_TGZ [PREVIOUS_TGZ]',
)
function version(file) {
  const match = basename(file).match(/^fastagent-(\d+\.\d+\.\d+)-linux-x86_64\.tar\.gz$/)
  assert.ok(match, 'Expected a versioned FastAgent Linux x86_64 archive')
  return match[1]
}
const model = 'studio-fixture'
const input = { prompt: 'solid color swatch', size: '512x512', seed: 1 }
function chunk(name, bytes) {
  const buf = Buffer.alloc(12 + bytes.length)
  buf.writeUInt32BE(bytes.length)
  buf.write(name, 4)
  bytes.copy(buf, 8)
  buf.writeUInt32BE(crc32(buf.subarray(4, -4)), buf.length - 4)
  return buf
}
const ihdr = Buffer.alloc(13)
ihdr.writeUInt32BE(512)
ihdr.writeUInt32BE(512, 4)
ihdr.set([8, 6], 8)
const png = Buffer.concat([
  Buffer.from('89504e470d0a1a0a', 'hex'),
  chunk('IHDR', ihdr),
  chunk('IDAT', deflateSync(Buffer.alloc(512 * (1 + 4 * 512)))),
  chunk('IEND', Buffer.alloc(0)),
])
const offers = []
let jobs = 0
const world = 'world_' + '1'.repeat(32)
const firstClip = 'video_' + '2'.repeat(32)
const nextClip = 'video_' + '3'.repeat(32)
let released = false
const videoInput = { prompt: 'solid color swatch', size: '832x480', frames: 124, seed: 4 }
const worldInput = { prompt: 'solid color swatch', size: '384x224', seed: 42 }
const clips = []
function provider(engine, capabilities, handler) {
  const server = createServer((req, res) => {
    req.resume()
    const send = (data) => res.end(JSON.stringify(data))
    if (req.url === '/health') return send({ status: 'ready' })
    if (req.url === '/v1/plugin') return send({ schema: 1, engine, capabilities })
    handler(req, res, send)
  })
  return { engine, server }
}
const providers = [
  provider('fasth3', ['video.generate', 'video.animate'], (req, res, send) => {
    if (req.url === '/v1/videos')
      return send({ ...videoInput, id: 'video_1_1', fps: 24, status: 'completed', mode: 't2va' })
    if (req.url === '/v1/videos/video_1_1/content')
      return res.writeHead(200, { 'content-type': 'video/mp4' }).end(clips[0])
    res.writeHead(404).end()
  }),
  provider('fastnomas', ['world.create', 'world.move'], (req, res, send) => {
    if (req.url === '/v1/worlds') return send({ ...worldInput, id: world, current_job: firstClip })
    if (req.url === '/v1/worlds/' + world + '/actions') return send({ id: nextClip, status: 'queued' })
    if (req.url === '/v1/worlds/' + world && req.method === 'DELETE') {
      released = true
      return send({})
    }
    for (const [i, id] of [firstClip, nextClip].entries()) {
      if (req.url === '/v1/videos/' + id)
        return send({
          ...worldInput,
          id,
          world_id: world,
          frames: 20,
          fps: 24,
          start_frame: 20 * i,
          segment_index: i + 1,
          action: i ? 'forward' : 'stay',
          status: 'completed',
        })
      if (req.url === '/v1/videos/' + id + '/content')
        return res.writeHead(200, { 'content-type': 'video/mp4' }).end(clips[1])
    }
    res.writeHead(404).end()
  }),
]
const service = createServer(async (req, res) => {
  let body = ''
  for await (const part of req) body += part
  const send = (value) =>
    res.writeHead(200, { 'content-type': 'application/json' }).end(JSON.stringify(value))
  switch (req.url) {
    case '/v1/capabilities':
      return send({
        schema: 1,
        engine: 'fixture',
        model,
        instance: 'test',
        context: 65536,
        max_concurrent_requests: 1,
        prefix_cache: false,
        protocols: ['chat/completions', 'messages'],
        stream: true,
        metrics: '/metrics',
        metrics_schema: 1,
      })
    case '/health':
      return send({ status: 'ready' })
    case '/v1/plugin':
      return send({ schema: 1, engine: 'fastqwenimage', capabilities: ['image.generate', 'image.edit'] })
    case '/v1/images/jobs':
      jobs++
      return send({ ...input, id: 'image_1_1', status: 'completed' })
    case '/v1/images/jobs/image_1_1/content':
      return res.writeHead(200, { 'content-type': 'image/png' }).end(png)
    case '/v1/messages':
      break
    default:
      return res.writeHead(404).end()
  }
  const request = JSON.parse(body)
  const names = (request.tools ?? []).map((t) => t.name)
  offers.push(names)
  const handle = body.match(/world_id=(world_[a-f0-9]{32})/)?.[1]
  const [tool, args] =
    [
      ['image_generate', input],
      ['video_generate', videoInput],
      ['world_create', worldInput],
      ['world_move', { world_id: handle, action: 'forward' }],
    ][offers.length - 1] ?? []
  const call = tool && names.includes(tool)
  res.writeHead(200, { 'content-type': 'text/event-stream' })
  const event = (type, v = {}) =>
    res.write('event: ' + type + '\ndata: ' + JSON.stringify({ type, ...v }) + '\n\n')
  event('message_start', {
    message: {
      type: 'message',
      id: 'msg_test',
      model,
      role: 'assistant',
      content: [],
      usage: { input_tokens: 50, output_tokens: 0 },
    },
  })
  event('content_block_start', {
    index: 0,
    content_block: call
      ? { type: 'tool_use', id: 'tool_' + offers.length, name: tool, input: {} }
      : { type: 'text', text: '' },
  })
  event('content_block_delta', {
    index: 0,
    delta: call
      ? { type: 'input_json_delta', partial_json: JSON.stringify(args) }
      : { type: 'text_delta', text: 'OK' },
  })
  event('content_block_stop', { index: 0 })
  event('message_delta', {
    delta: { stop_reason: call ? 'tool_use' : 'end_turn' },
    usage: { output_tokens: 8 },
  })
  event('message_stop')
  res.end()
})
async function until(fn) {
  const end = Date.now() + 16000
  while (Date.now() < end) {
    const result = await fn()
    if (result) return result
    await pause(80)
  }
  throw Error('timeout waiting for ' + fn.toString().slice(0, 220))
}
const home = await mkdtemp(join(tmpdir(), 'fastagent-release-'))
let child, exited
try {
  service.listen(0, '127.0.0.1')
  await once(service, 'listening')
  const port = service.address().port
  const config = join(home, 'plugin.json')
  const engines = [{ engine: 'fastqwenimage', endpoint: 'http://127.0.0.1:' + port }]
  for (const [i, { engine, server }] of providers.entries()) {
    const clip = join(home, engine + '.mp4')
    execFileSync(
      'ffmpeg',
      [
        '-loglevel',
        'error',
        '-f',
        'lavfi',
        '-i',
        'color=blue:s=' + (i ? worldInput.size : videoInput.size) + ':r=24',
        ...(i ? [] : ['-f', 'lavfi', '-i', 'anullsrc=r=48000:cl=stereo', '-c:a', 'aac', '-shortest']),
        '-c:v',
        'libx264',
        '-preset',
        'ultrafast',
        '-threads',
        '2',
        '-frames:v',
        i ? '20' : '124',
        clip,
      ],
      { timeout: 10000 },
    )
    clips.push(await readFile(clip))
    server.listen(0, '127.0.0.1')
    await once(server, 'listening')
    engines.push({ engine, endpoint: 'http://127.0.0.1:' + server.address().port })
  }
  await writeFile(
    config,
    JSON.stringify({ engines, allow: ['image.generate', 'video.generate', 'world.create', 'world.move'] }),
  )
  const root = join(home, 'agents')
  for (const dir of ['cache', 'jobs']) await mkdir(join(root, dir), { recursive: true })
  for (const file of [current, previous].filter(Boolean))
    await copyFile(file, join(root, 'cache', basename(file)))
  child = spawn(hub, ['attach', String(port), '--port', '0'], {
    cwd: home,
    stdio: ['ignore', 'pipe', 'inherit'],
    env: {
      HOME: home,
      PATH: '/usr/sbin:/usr/bin:/sbin:/bin',
      FASTLLM_HUB_HOME: join(home, 'hub'),
      FASTLLM_HUB_AGENT_HOME: root,
      FASTPLUGIN_NODE: process.execPath,
      FASTPLUGIN_CONFIG: config,
      FASTPLUGIN_CLI: cli,
    },
  })
  exited = once(child, 'exit')
  const lines = createInterface({ input: child.stdout })
  const [start] = await Promise.race([once(lines, 'line'), exited])
  const origin = String(start).match(/http:\/\/127\.0\.0\.1:\d+/)?.[0]
  assert.ok(origin, String(start))
  async function post(path, header, data) {
    const response = await fetch(origin + path, {
      method: 'POST',
      headers: { Origin: origin, 'Content-Type': 'application/json', [header]: '1' },
      body: JSON.stringify(data),
      signal: AbortSignal.timeout(10000),
    })
    const text = await response.text()
    assert.ok(response.ok, text.slice(0, 300))
    const reply = JSON.parse(text)
    assert.ok(!reply.error, reply.error)
    return reply.result
  }
  const rpc = (method, params = {}) =>
    post('/api/v1', 'X-FastLLM-Hub', { version: 1, request_id: 'package', method, params })
  const state = () => rpc('agent.state')
  const adapter = (s) => s.agents.find((a) => a.id === 'fastagent')
  const select = (file) => rpc('agent.select', { agent: 'fastagent', version: version(file) })
  const previousStatus = previous && version(previous) === '0.1.1' ? 'upgrade' : 'configured'
  assert.equal(adapter(await state()).versions[0].version, version(current))
  for (const file of [previous, current].filter(Boolean)) {
    const job = await rpc('agent.install', { agent: 'fastagent', version: version(file) })
    await until(async () => {
      const report = await rpc('agent.read', { id: job.id })
      if (report.status === 'running') return false
      assert.equal(report.status, 'done', report.error)
      return true
    })
  }
  if (previous) {
    assert.equal(adapter(await state()).current, version(previous))
    assert.equal((await state()).fastplugin.status, previousStatus)
  }
  assert.equal((await select(current)).fastplugin.status, 'configured')
  const opened = await rpc('agent.web.open', { agent: 'fastagent', version: version(current), model })
  const path = await until(async () => (await state()).web?.path)
  const studio = (method, params = {}, s = {}) =>
    post(path + 'api/call', 'X-Fast-Agent-UI', {
      method,
      params,
      thread: s.thread?.id,
      project: s.thread?.project,
      run: s.run,
    })
  async function turn(permission) {
    const s = await studio('snapshot')
    await studio(
      'begin',
      {
        text: 'Generate an image and video of a solid color swatch, create a world and move forward.',
        effort: 'off',
        web_mode: 'off',
        permission,
        model_revision: s.connection.revision,
      },
      s,
    )
    return until(async () => {
      const v = await studio('snapshot')
      return !v.busy && v
    })
  }
  const result = await turn('review')
  const files = result.thread.items.map((item) => item.download).filter(Boolean)
  assert.equal(files.length, 4, JSON.stringify({ offers, items: result.thread.items }).slice(-1400))
  assert.ok(!offers[0].includes('image_edit') && !offers[0].includes('video_animate'))
  for (const [i, expected] of [png, clips[0], clips[1], clips[1]].entries()) {
    const meta = files[i]
    assert.equal(meta.sha256, createHash('sha256').update(expected).digest('hex'))
    const file = await studio('download', { source: meta.run, leaf: meta.leaf }, result)
    assert.ok(Buffer.from(file.data, 'base64').equals(expected), 'attachment mismatch: ' + meta.leaf)
  }
  assert.ok(released, 'world must be released after the turn')
  const first = offers.length
  await turn('read')
  assert.ok(
    offers.length > first &&
      offers.slice(first).every((names) => !names.some((n) => /^(image|video|world)_/.test(n))),
  )
  assert.equal(jobs, 1)
  await until(async () => !(await state()).web?.busy)
  await rpc('agent.web.close', { id: opened.id })
  if (previous) {
    assert.equal((await select(previous)).fastplugin.status, previousStatus)
    assert.equal((await select(current)).fastplugin.status, 'configured')
  }
  console.log(
    'PASS',
    version(current),
    'Hub install, Studio, MCP, PNG, MP4, world create/move/release, read-only isolation',
    previous ? 'and rollback' : '',
  )
} finally {
  if (child?.pid && child.exitCode === null) child.kill()
  if (exited) await exited
  service.closeAllConnections()
  service.close()
  for (const { server } of providers) {
    server.closeAllConnections()
    server.close()
  }
  await rm(home, { recursive: true, force: true })
}
