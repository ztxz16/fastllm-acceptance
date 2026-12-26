import { readFile, mkdir, writeFile } from 'node:fs/promises'
import { join, delimiter } from 'node:path'
import { exec, check, digest } from './process.mjs'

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

// Runtime 0.2 has no Hy4.1-specific simulation fixtures. Preserve its original
// image report and run the INT4 planner independently with CUDA hidden.
export async function hyPlans(plan, sm) {
  const base = {
    schema: 1,
    sm,
    gpu_mib: 49152,
    host_mib: 131072,
    context: 4096,
    cards: 1,
    concurrency: 1,
    speculative: 'dfly',
    draft_tokens: 4,
    kv: 'bf16',
    candidate: 0,
  }
  const result = await plan(base)
  const p = result.plans?.[0]
  check(
    result.schema === 1 &&
      result.engine === 'fasthy4flash' &&
      p?.mode === 'hybrid' &&
      p.context === base.context &&
      p.concurrency === 1 &&
      p.kv === 'bf16' &&
      p.speculative === 'dfly' &&
      p.draft_tokens === 4 &&
      p.estimate_mib?.peak <= base.gpu_mib &&
      p.estimate_mib?.host <= base.host_mib,
    'invalid Hy4.1 Flash hybrid DFly plan',
  )
  const plans = { dfly: 'hybrid, BF16 KV, DFly2.1 x4' }
  for (const [name, change, reason] of [
    ['wrong_sm', { sm: 999 }, 'GPU architecture mismatch'],
    ['multi_slot', { concurrency: 2 }, 'DFly requires one sequence without PP'],
  ]) {
    try {
      await plan({ ...base, ...change })
    } catch (error) {
      check(
        error.message.includes('exit 1 ') && error.message.includes(reason),
        'unexpected planner error: ' + error.message,
      )
      plans[name] = 'rejected: ' + reason
      continue
    }
    throw Error('expected planner rejection for ' + name)
  }
  return plans
}

export async function inspect(cfg, out, e, sm) {
  const dir = join(out, 'images', e.id, 'sm' + sm)
  const hy = e.model && e.id === 'fasthy4flash'
  await mkdir(dir, { recursive: true })
  const args = [
    '-DBUILD=' + build(cfg, e, sm),
    '-DSM=' + sm,
    '-DOUTPUT=' + dir,
    '-DLEVEL=' + (e.model && !hy ? 'simulate' : 'image'),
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
  const record = JSON.parse(await readFile(join(dir, 'report.json'), 'utf8'))
  const data = inspectReport(record, e.id, sm, Boolean(e.model && !hy))
  if (hy) {
    check(
      record.checks.plan?.status === 'PASS' && record.planning?.plans?.[0]?.speculative === 'off',
      'missing Hy4.1 Flash non-speculative plan',
    )
    const exe = join(build(cfg, e, sm), e.id)
    const env = { ...libraryEnv(cfg, sm), CUDA_VISIBLE_DEVICES: '' }
    data.plans = await hyPlans(
      async (request) =>
        JSON.parse(
          await exec(exe, ['--plan-json', e.model], {
            env,
            timeout: 90000,
            input: JSON.stringify(request) + '\n',
          }),
        ),
      sm,
    )
    const library = join(build(cfg, e, sm), 'engine', 'libhy4_engine.so')
    check(
      (await digest(exe)) === data.exe && (await digest(library)) === data.image,
      'engine changed during planning',
    )
    await writeFile(join(dir, 'hy-plans.json'), JSON.stringify(data.plans, null, 2))
  }
  return data
}
