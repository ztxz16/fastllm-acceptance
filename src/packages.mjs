import { join, basename } from 'node:path'
import { readFile, chmod, mkdtemp, link, stat } from 'node:fs/promises'
import { check, digest, exec } from './process.mjs'

const clean = { clean: true, env: { CUDA_VISIBLE_DEVICES: '' } }
function linuxEngine(p) {
  return (
    p.kind === 'engine' &&
    p.target.os === 'linux' &&
    p.target.arch === 'x86_64' &&
    p.target.backend === 'cuda'
  )
}

export function checkCoverage(cat, targets) {
  const covered = new Set([...targets].map(({ engine, sm }) => findPackage(cat, engine, sm)))
  const omitted = cat.packages.filter((p) => linuxEngine(p) && !covered.has(p))
  check(!omitted.length, 'untested packages in signed catalog: ' + omitted.map((p) => p.id).join(', '))
}

export function findPackage(cat, id, sm) {
  const entries = cat.packages.filter(
    (p) => linuxEngine(p) && (p.id === id || p.id.startsWith(id + '-')) && p.target.sm === sm,
  )
  check(entries.length === 1, 'expected exactly one signed package for ' + id + ' sm' + sm)
  return entries[0]
}
export async function openCatalog(cfg, root) {
  const { folder, key, channel, floor, previous } = cfg.packages
  async function open(dir, min) {
    const args = [join(dir, 'catalog.json'), channel, key, join(dir, 'catalog.sig'), String(min)]
    const hash = await digest(args[0])
    await exec(cfg.hub, ['verify', ...args], clean)
    const cat = JSON.parse(await readFile(args[0], 'utf8'))
    check(hash === (await digest(args[0])), 'catalog changed during verification')
    const rehearsal = await stat(join(dir, 'REHEARSAL.txt')).then(
      () => true,
      () => false,
    )
    return { dir, cat, args, hash, rehearsal }
  }
  const current = await open(folder, floor)
  const prior = previous ? await open(previous, 1) : null
  if (prior) check(prior.cat.sequence < current.cat.sequence, 'previous catalog must have a lower sequence')
  const deps = new Map()
  const verified = new Map()
  const stage = async (p) => {
    const dir = join(root, 'stage-' + p.id)
    await exec(cfg.hub, ['stage', ...current.args, p.id, folder, dir], clean)
    return dir
  }
  async function inspect(id, sm, artifact) {
    const p = findPackage(current.cat, id, sm)
    const file = p.files.find((f) => f.file === id)
    check(
      file?.content.sha256 === artifact.exe && p.files.some((f) => f.content.sha256 === artifact.image),
      'package is not the inspected image',
    )
    const dir = await stage(p)
    const names = new Set(p.files.map((f) => f.file.toLowerCase()))
    for (const required of p.requires) {
      const dep = current.cat.packages.find((d) => d.id === required && d.kind === 'runtime')
      check(dep, 'unknown runtime dependency')
      if (!deps.has(required)) deps.set(required, stage(dep))
      const src = await deps.get(required)
      for (const f of dep.files) {
        check(!names.has(f.file.toLowerCase()), 'duplicate runtime file')
        names.add(f.file.toLowerCase())
        await link(join(src, f.file), join(dir, f.file))
      }
    }
    const program = join(dir, id)
    await chmod(program, 0o700)
    // Hub also prepends the verified package directory for a managed engine.
    const opts = { clean: true, cwd: dir, env: { CUDA_VISIBLE_DEVICES: '', LD_LIBRARY_PATH: dir } }
    const libs = await exec('ldd', [program], opts)
    const missing = [...libs.matchAll(/^\s*(\S+) => not found/gm)].map((m) => m[1])
    check(!missing.length, 'missing dependencies: ' + missing.join(', '))
    const systemCUDA = []
    for (const [, lib, path] of libs.matchAll(
      /^\s*(lib(?:cudart|cublas|cufft|nvrtc|nccl)\S+) => (.+?) \(0x/gm,
    )) {
      if (!path.startsWith(dir + '/')) {
        check(!names.has(lib.toLowerCase()), 'bundled CUDA dependency not loaded ' + lib)
        systemCUDA.push(lib)
      }
    }
    const d = JSON.parse(await exec(program, ['--describe-json'], opts))
    check(d.engine === id && d.schema === 1 && d.sm === sm, 'staged engine description mismatch')
    verified.set(artifact, { ...artifact, program })
    return {
      id: p.id,
      version: p.version,
      source: p.source,
      requires: p.requires,
      systemCUDA,
      exe: artifact.exe,
    }
  }
  return { current, prior, inspect, verified }
}

// Use only the Hub updater's public CLI in a fresh home. Both versions must be
// signed by the configured key, have distinct executables and pass Hub startup.
export async function upgrade(cfg, root, release, id, sm, env, startModel, bench) {
  const home = await mkdtemp(join(root, 'upgrade-'))
  const opts = { clean: true, env: { ...env, FASTLLM_HUB_HOME: home } }
  const cmd = (...args) => exec(cfg.hub, ['update', ...args], opts)
  const active = async (p, pending) => {
    const status = JSON.parse(await cmd('status'))
    const slot = status.slots.find((s) => s.name === id)
    check(
      slot?.active.id === p.id && slot.active.version === p.version && slot.pending === pending,
      'wrong active version or health status',
    )
    const program = (await cmd('path', id)).trim()
    check(
      basename(program) === id &&
        (await digest(program)) === p.files.find((f) => f.file === id).content.sha256,
      'unexpected active binary',
    )
    return program
  }
  const previous = findPackage(release.prior.cat, id, sm)
  const candidate = findPackage(release.current.cat, id, sm)
  check(
    previous.version !== candidate.version &&
      previous.files.find((f) => f.file === id)?.content.sha256 !==
        candidate.files.find((f) => f.file === id)?.content.sha256,
    'upgrade needs two distinct versions and binaries',
  )
  async function install(feed, p) {
    await cmd('offline', cfg.packages.channel, cfg.packages.key, feed.dir)
    const checked = JSON.parse(await cmd('check'))
    check(
      checked.offline === true &&
        checked.sequence === feed.cat.sequence &&
        (await digest(join(home, 'releases-v1', feed.hash + '.json'))) === feed.hash,
      'offline catalog not selected',
    )
    const install = JSON.parse(await cmd('install', p.id))
    check(install.result?.version === p.version && !install.error, 'install failed')
    return active(p, true)
  }
  const old = await install(release.prior, previous)
  await startModel(home)
  await active(previous, false)
  await install(release.current, candidate)
  const data = await bench(home)
  await active(candidate, false)
  await cmd('rollback', id)
  check((await active(previous, false)) === old, 'rollback changed installation path')
  await startModel(home)
  return {
    ...data,
    upgrade: {
      previous: previous.version,
      current: candidate.version,
      rollback: previous.version,
      healthy: true,
    },
  }
}
