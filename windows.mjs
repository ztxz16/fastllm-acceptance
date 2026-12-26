import { parseArgs } from 'node:util'
import { execFile } from 'node:child_process'
import { promisify } from 'node:util'
import { join, resolve, basename, dirname } from 'node:path'
import { mkdir, readFile, writeFile, mkdtemp, stat, rm } from 'node:fs/promises'
import { check, digest } from './src/process.mjs'
import { html } from './src/report.mjs'

const { values: v } = parseArgs({
  options: Object.fromEntries(
    ['hub', 'folder', 'key', 'channel', 'floor', 'out'].map((k) => [k, { type: 'string' }]),
  ),
})
const begin = Date.now()
check(process.platform === 'win32' && process.arch === 'x64', 'requires Windows x64')
check(
  v.hub && v.folder && v.key && ['preview', 'stable'].includes(v.channel) && /^[1-9]\d*$/.test(v.floor),
  'supply --hub EXE --folder DIRECTORY --key KEY --channel preview|stable --floor N',
)
const hub = resolve(v.hub),
  folder = resolve(v.folder),
  key = resolve(v.key)
const out = resolve(v.out ?? 'runs/windows-' + begin)
await mkdir(dirname(out), { recursive: true })
await mkdir(out)
const home = await mkdtemp(join(out, '节点 验收-'))
const env = {
  SystemRoot: process.env.SystemRoot,
  PATH: join(process.env.SystemRoot, 'System32'),
  TEMP: home,
  TMP: home,
  APPDATA: home,
  LOCALAPPDATA: home,
  USERPROFILE: home,
  FASTLLM_HUB_HOME: home,
  CUDA_VISIBLE_DEVICES: '',
}
const run = async (file, args) =>
  (await promisify(execFile)(file, args, { env, cwd: home, windowsHide: true, timeout: 60000 })).stdout.trim()
const update = async (...args) => JSON.parse(await run(hub, ['update', ...args]))
const catalog = join(folder, 'catalog.json')
const report = {
  schema: 'fastllm.acceptance.v1',
  selection: { mode: 'windows' },
  started: new Date(begin).toISOString(),
  runtime: 'Windows x64',
  status: 'FAIL',
  rows: [],
  errors: [],
}
try {
  const sha256 = await digest(catalog)
  await run(hub, ['verify', catalog, v.channel, key, join(folder, 'catalog.sig'), v.floor])
  const feed = JSON.parse(await readFile(catalog, 'utf8'))
  report.catalog = {
    sha256,
    sequence: feed.sequence,
    channel: feed.channel,
    rehearsal: await stat(join(folder, 'REHEARSAL.txt')).then(
      () => true,
      () => false,
    ),
  }
  report.hub = await digest(hub)
  await run(hub, ['update', 'offline', v.channel, key, folder])
  const checked = await update('check')
  check(
    checked.offline === true && checked.sequence === feed.sequence && (await digest(catalog)) === sha256,
    'catalog selection failed',
  )
  for (const engine of ['fastllm-hub', 'fastllm-gateway', 'fastllm-hub-desktop', 'fastagent']) {
    const row = { engine, kind: 'windows', status: 'FAIL' }
    report.rows.push(row)
    try {
      const p = feed.packages.find((p) => p.id === engine + '-windows-x86_64')
      check(
        p?.kind === 'application' && p.target.os === 'windows' && p.target.arch === 'x86_64',
        'Windows package missing',
      )
      const installed = await update('install', p.id)
      const exe = installed.result?.path
      check(
        exe && basename(exe) === engine + '.exe' && installed.result.version === p.version,
        'installation failed',
      )
      const expected = p.files.find((f) => f.file === basename(exe))?.content.sha256
      check((await digest(exe)) === expected, 'installed digest mismatch')
      const again = await update('install', p.id)
      check(again.result?.current === true && again.result.bytes === 0, 'repeat install changed binary')
      if (engine !== 'fastllm-hub-desktop')
        check((await run(exe, ['--version'])).split(/\s+/).at(-1) === p.version, 'version mismatch')
      row.data = {
        id: p.id,
        version: p.version,
        sha256: expected,
        versionChecked: engine !== 'fastllm-hub-desktop',
        repeatBytes: 0,
      }
      row.status = 'PASS'
    } catch (e) {
      row.error = e.message
    }
  }
  if (report.rows.every((t) => t.status === 'PASS')) {
    await rm(home, { recursive: true, maxRetries: 3 })
    report.status = 'PASS'
  }
} catch (e) {
  report.errors.push(e.message)
}
report.elapsedMs = Date.now() - begin
await writeFile(join(out, 'report.json'), JSON.stringify(report, null, 2))
await writeFile(join(out, 'report.html'), html(report))
console.log(
  report.status,
  report.rows.map((t) => t.engine + ' ' + t.status),
  report.elapsedMs + ' ms',
  report.errors,
)
if (report.status !== 'PASS') process.exitCode = 1
