import { readFile, mkdir } from 'node:fs/promises'
import { join, delimiter } from 'node:path'
import { exec, check } from './process.mjs'

const expectedPlans = {
  fastq4: ['hybrid', 'mtp', 'strict', 'w4a4', 'w4a8', 'fp8_on_packed', 'fp8'],
  fastnano: ['hybrid', 'mtp', 'pp_mtp'],
  fastmuse: ['fp8', 'low_memory', 'resident'],
  fastdsv41: ['dspark', 'fp16_kv'],
}

export function build(cfg, e, sm) {
  return join(cfg.images, e.id, e.build ?? 'sm' + sm)
}
export function libraryEnv(cfg, sm) {
  const lib = cfg.libraries?.[sm]
  return lib ? { LD_LIBRARY_PATH: [lib, process.env.LD_LIBRARY_PATH].filter(Boolean).join(delimiter) } : {}
}
export function inspectReport(r, engine, sm, simulate) {
  check(
    r.schema === 1 && r.engine === engine && r.sm === sm && r.level === (simulate ? 'simulate' : 'image'),
    'unexpected image report',
  )
  check(
    r.result === 'PASS' &&
      r.description?.engine === engine &&
      r.checks.image.status === 'PASS' &&
      r.checks.contract.status === 'PASS',
    'image or contract failed',
  )
  const checks = Object.entries(r.checks)
  const symbols = checks.filter(([k]) => k.startsWith('image.'))
  const simulations = checks.filter(([k]) => k.startsWith('sim.'))
  const cli = Number(r.description.sm) !== sm
  check(
    !cli || (engine === 'fastdsv41' && sm < 120 && Number(r.description.sm) === 120),
    'unexpected CLI target',
  )
  check(symbols.length > 0 && symbols.every(([, v]) => v.status === 'PASS'), 'missing kernel evidence')
  check(
    !simulate ||
      (simulations.length > 0 &&
        simulations.every(([, v]) => v.status === 'PASS') &&
        (cli ? r.checks['sim.cli_only']?.status === 'PASS' : r.checks.plan?.status === 'PASS')),
    'missing planner evidence',
  )
  if (simulate && !cli) {
    for (const key of ['wrong_sm', ...(expectedPlans[engine] ?? [])])
      check(r.checks['sim.' + key]?.status === 'PASS', 'missing planner check ' + key)
  }
  check(
    [r.manifest, r.exe_sha256, r.image_sha256].every((v) => /^[a-f0-9]{64}$/.test(v)),
    'missing artifact hash',
  )
  return {
    profile: r.profile,
    cli,
    cubins: r.checks.image.detail,
    kernels: symbols.map(([k]) => k.slice(6)),
    plans: Object.fromEntries(simulations.map(([k, v]) => [k.slice(4), v.detail])),
    manifest: r.manifest,
    exe: r.exe_sha256,
    image: r.image_sha256,
    precision: r.description.precision,
  }
}

export async function inspect(cfg, out, e, sm) {
  const dir = join(out, 'images', e.id, 'sm' + sm)
  await mkdir(dir, { recursive: true })
  const args = [
    '-DBUILD=' + build(cfg, e, sm),
    '-DSM=' + sm,
    '-DOUTPUT=' + dir,
    '-DLEVEL=' + (e.model ? 'simulate' : 'image'),
  ]
  if (e.model) args.push('-DMODEL=' + e.model)
  if (e.fp8) args.push('-DFP8_MODEL=' + e.fp8)
  args.push('-P', join(cfg.runtime, 'acceptance/run.cmake'))
  try {
    await exec('cmake', args, { env: { ...libraryEnv(cfg, sm), CUDA_VISIBLE_DEVICES: '' }, timeout: 240000 })
  } catch (err) {
    const failure = await readFile(join(dir, 'report.json'), 'utf8').catch(() => null)
    if (failure) {
      const details = Object.entries(JSON.parse(failure).checks).filter(([, v]) => v.status === 'FAIL')
      const diagnostic = await readFile(join(dir, 'describe.err'), 'utf8').catch(() => '')
      if (details.length) throw new Error(diagnostic.trim().slice(-500) + ' ' + JSON.stringify(details))
    }
    throw err
  }
  return inspectReport(
    JSON.parse(await readFile(join(dir, 'report.json'), 'utf8')),
    e.id,
    sm,
    Boolean(e.model),
  )
}
