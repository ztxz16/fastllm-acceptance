// Refresh the compiler dependency graph before looking up a
// binary so a newly shadowed header cannot silently reuse an older artifact.
import { createHash } from 'node:crypto'
import {
  mkdir,
  mkdtemp,
  rename,
  readFile,
  writeFile,
  copyFile,
  stat,
  realpath,
  rmdir,
} from 'node:fs/promises'
import { delimiter, dirname, join, resolve } from 'node:path'
import { check, digest, exec, pool } from './process.mjs'

const memo = new Map()
// Nested launchers may prepend the same toolchain twice. Only the first
// occurrence affects executable lookup. Preserve order and empty entries.
export function compilerPath(value = process.env.PATH) {
  return value == null ? value : [...new Set(value.split(delimiter))].join(delimiter)
}
function once(key, fn) {
  if (!memo.has(key)) memo.set(key, fn())
  return memo.get(key)
}
async function fileHash(file) {
  return once('file:' + file, () => digest(file))
}
async function toolchain(nvcc, cuda) {
  const locate = async (name) => realpath((await exec('which', [name])).trim())
  const compiler = await locate(nvcc)
  const root = resolve(dirname(compiler), '..')
  const host = await locate('g++')
  const cc1 = (await exec(host, ['-print-prog-name=cc1plus'])).trim()
  const files = [
    compiler,
    host,
    cc1,
    await locate('ld'),
    ...(cuda
      ? [
          'bin/nvcc.profile',
          'bin/ptxas',
          'bin/nvlink',
          'bin/cudafe++',
          'bin/fatbinary',
          'nvvm/bin/cicc',
          'lib64/libcudart_static.a',
        ].map((p) => join(root, p))
      : []),
  ]
  const sums = await Promise.all(files.map(fileHash))
  const env = Object.entries(process.env)
    .filter(([k]) =>
      /^(PATH|CUDA.*|NVCC.*|.*INCLUDE_PATH|CPATH|LIBRARY_PATH|LD_LIBRARY_PATH|GCC_EXEC_PREFIX|COMPILER_PATH)$/.test(
        k,
      ),
    )
    .map(([name, value]) => [name, name === 'PATH' ? compilerPath(value) : value])
    .sort()
  return { files, sums, env }
}
export async function cacheKey(nvcc, args, dir, cuda = true) {
  const [info, raw] = await Promise.all([
    once('toolchain:' + cuda + ':' + nvcc, () => toolchain(nvcc, cuda)),
    exec(nvcc, [...args, '-M', '-MT', 'dependency'], { cwd: dir }),
  ])
  const deps = raw
    .replace(/\\\r?\n/g, ' ')
    .replace(/^dependency\s*:/gm, '')
    .trim()
    .split(/(?<!\\)\s+/)
    .map((s) => resolve(dir, s.replace(/\\ /g, ' ')))
  check(deps.length > 2 && deps.some((x) => x.endsWith('cuda_runtime.h')), 'incomplete nvcc dependencies')
  const unique = [...new Set(deps)]
  const stable = (s) => s.replace(dir + '/', './')
  const hashes = new Array(unique.length)
  await pool([...unique.keys()], 12, async (i) => {
    hashes[i] = await fileHash(unique[i])
  })
  return createHash('sha256')
    .update(JSON.stringify([info, args.map(stable), unique.map(stable), hashes]))
    .digest('hex')
}
export async function cachedBuild(root, key, bin, build, executable = true) {
  const entry = join(root, 'v1', key)
  try {
    const expected = await readFile(join(entry, 'sha256'), 'utf8')
    await copyFile(join(entry, 'probe'), bin)
    if ((await digest(bin)) === expected && (!executable || (await stat(bin)).mode & 0o100)) return true
  } catch (e) {
    if (e.code !== 'ENOENT') throw e
  }
  await build()
  await mkdir(dirname(entry), { recursive: true, mode: 0o700 })
  const tmp = await mkdtemp(join(dirname(entry), '.staging-'))
  await copyFile(bin, join(tmp, 'probe'))
  await writeFile(join(tmp, 'sha256'), await digest(bin))
  try {
    await rename(tmp, entry)
  } catch (e) {
    if (!['EEXIST', 'ENOTEMPTY'].includes(e.code)) throw e
    // A concurrent writer or a corrupt entry. Replace atomically at the file level.
    await rename(join(tmp, 'probe'), join(entry, 'probe'))
    await rename(join(tmp, 'sha256'), join(entry, 'sha256'))
    await rmdir(tmp)
  }
  return false
}
