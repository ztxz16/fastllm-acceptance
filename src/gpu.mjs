import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { readFile, writeFile, mkdir } from 'node:fs/promises'
import { setTimeout as sleep } from 'node:timers/promises'
import { check, exec, start, digest } from './process.mjs'
import { cacheKey, cachedBuild } from './cache.mjs'

export async function device(index) {
  const values = (
    await exec('nvidia-smi', [
      '-i',
      String(index),
      '--query-gpu=index,name,uuid,compute_cap,memory.total,memory.free,memory.used,driver_version',
      '--format=csv,noheader,nounits',
    ])
  )
    .trim()
    .split(/,\s*/)
  const [id, name, uuid, cap, total, free, used, driver] = values
  check(
    values.length === 8 &&
      Number(id) === index &&
      /^GPU-[\da-f-]+$/i.test(uuid) &&
      /^\d+\.\d$/.test(cap) &&
      [total, free, used].every((v) => /^\d+$/.test(v)),
    'invalid nvidia-smi response',
  )
  return {
    index,
    name,
    uuid,
    sm: Number(cap.replace('.', '')),
    totalMiB: +total,
    freeMiB: +free,
    usedMiB: +used,
    driver,
  }
}
export async function idle(gpu, delay = false) {
  for (let i = 0; ; i++) {
    const [live, apps] = await Promise.all([
      device(gpu.index),
      exec('nvidia-smi', ['-i', gpu.uuid, '--query-compute-apps=pid', '--format=csv,noheader,nounits']),
    ])
    check(live.uuid === gpu.uuid, 'GPU changed')
    if (!apps.trim() && live.usedMiB < 100) return
    check(delay && i < 12, 'GPU ' + gpu.index + ' is occupied (' + live.usedMiB + ' MiB)')
    await sleep(250)
  }
}
export async function exclusive(gpu, run) {
  const lock = start(
    'flock',
    ['-n', '/tmp/fastllm-acceptance-' + gpu.uuid + '.lock', 'sh', '-c', 'echo LOCKED; cat >/dev/null'],
    { timeout: 3600000 },
  )
  try {
    await lock.ready(/LOCKED/)
    await idle(gpu)
    return await run({ CUDA_VISIBLE_DEVICES: gpu.uuid })
  } finally {
    await lock.close(true)
  }
}

export const probes = {
  router: 'router256_top8 cases=32 PASS',
  topk: 'topk two streams x three replays, 65 rows each PASS',
  lru: 'lru protected slots and graph resize PASS',
}

// Adapt the host dispatcher only in the temporary test harness. The physical
// device guard stays in place. No CUDA headers, driver calls or kernels change.
export function harness(source, compute, physical) {
  check(compute <= physical, 'cannot execute newer virtual ISA on this GPU')
  const guard =
    /const int sm = (props?\.major\s*\*\s*10\s*\+\s*props?\.minor);\s*if \(sm != FLRT_TEST_SM\) return 77;/g
  check([...source.matchAll(guard)].length === 1, 'Runtime device guard changed, review adapter')
  const preamble =
    '#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != FLRT_TEST_SM * 10\n#error virtual architecture mismatch\n#endif\n'
  return (
    preamble +
    (compute === physical
      ? source
      : source.replace(guard, 'if (($1) != ' + physical + ') return 77;\n    const int sm = FLRT_TEST_SM;'))
  )
}

export async function compile(cfg, work, physical, compute, name, engineSource) {
  const dir = join(work, name + '-' + compute)
  await mkdir(dir, { recursive: true })
  const bin = join(dir, 'probe')
  const gencode = 'arch=compute_' + compute + ',code=sm_' + physical
  const args = ['-std=c++17', '-O2', '-gencode', gencode]
  if (name === 'reserve') {
    args.push(fileURLToPath(new URL('./reserve.cu', import.meta.url)))
  } else {
    const branch = name === 'branches'
    const path = branch
      ? fileURLToPath(new URL('./l1/branches.cu', import.meta.url))
      : join(cfg.runtime, 'tests', name + '.cu')
    const adapted = join(dir, 'test.cu')
    const raw = await readFile(path, 'utf8')
    const test = (branch ? raw : harness(raw, compute, physical)).trimEnd()
    check(test.endsWith('}') && test.split('int main() {').length === 2, 'unexpected test entry')
    await writeFile(
      adapted,
      test
        .slice(0, -1)
        .replace(
          'int main() {',
          'extern "C" __attribute__((visibility("default"))) int acceptance_probe() {',
        ) + '\nreturn 0;\n}\n',
    )
    args.push('--shared', '-Xcompiler=-fPIC,-fvisibility=hidden', '-Xlinker=-Bsymbolic')
    args.push('-I', join(cfg.runtime, 'include'), '-DFLRT_TEST_SM=' + compute, adapted)
    if (branch)
      args.push(
        '-I',
        join(engineSource, 'include'),
        '-I',
        join(engineSource, 'tests'),
        '-DFLRT_PHYSICAL_SM=' + physical,
      )
    if (name === 'topk') args.push(join(cfg.runtime, 'cuda/topk.cu'))
  }
  const nvcc = cfg.compilers?.[compute] ?? 'nvcc'
  const build = () => exec(nvcc, [...args, '-ldl', '-o', bin], { cwd: dir })
  let cached = false,
    cacheError
  let key
  if (!cfg.rebuild) {
    try {
      key = await cacheKey(nvcc, args, dir)
    } catch (e) {
      cacheError = e.message
    }
  }
  if (key) cached = await cachedBuild(cfg.cache, key, bin, build)
  else await build()
  const listing = await exec('cuobjdump', ['--list-elf', bin])
  const sections = [...listing.matchAll(/\.sm_(\d+)[af]?\.cubin/g)]
  check(sections.length && sections.every((m) => +m[1] === physical), 'unexpected cubin target')
  return {
    bin,
    cached,
    cacheError,
    gencode,
    sha256: await digest(bin),
    testSha256:
      name === 'reserve'
        ? undefined
        : await digest(
            name === 'branches'
              ? fileURLToPath(new URL('./l1/branches.cu', import.meta.url))
              : join(cfg.runtime, 'tests', name + '.cu'),
          ),
  }
}
export async function runProbes(work, rows, binaries, env) {
  const loader = join(work, 'loader')
  await exec('g++', [
    '-std=c++17',
    fileURLToPath(new URL('./loader.cpp', import.meta.url)),
    '-ldl',
    '-o',
    loader,
  ])
  const raw = await exec(
    loader,
    rows.map((r) => binaries.get(r).bin),
    { env, timeout: 60000 },
  )
  const parts = raw.trimEnd().split('END_PROBE')
  check(parts.length === rows.length + 1 && !parts.at(-1).trim(), 'missing CUDA module output')
  return parts
}
export function probeResult(binary, name, compute, stdout) {
  const expected = name === 'branches' ? 'GDN Step128, E2M1 and split graph PASS' : probes[name]
  check(expected && stdout.includes('sm=' + compute + ' ' + expected), 'missing test evidence ' + stdout)
  if (name === 'lru')
    check(stdout.includes('KV tail VMM alias and return PASS'), 'VMM loan and return not exercised')
  return {
    gencode: binary.gencode,
    cached: binary.cached,
    sha256: binary.sha256,
    testSha256: binary.testSha256,
    proof: stdout.trim().replace('sm=', 'compute='),
  }
}

export async function withBudget(gpu, env, bin, freeMiB, run) {
  await idle(gpu, true)
  const holder = start(bin, [String(freeMiB)], { env, timeout: 615000 })
  try {
    const reserved = JSON.parse(await holder.ready(/\{[^\n]+\}/))
    const live = await device(gpu.index)
    check(
      Math.abs(reserved.freeMiB - freeMiB) <= 128 && Math.abs(live.freeMiB - freeMiB) <= 128,
      'budget mismatch',
    )
    const data = await run(live)
    return { ...reserved, ...data }
  } finally {
    try {
      await holder.close(true)
    } finally {
      await idle(gpu, true)
    }
  }
}
