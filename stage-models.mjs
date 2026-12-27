import { parseArgs } from 'node:util'
import { join, resolve, basename, dirname, relative, sep } from 'node:path'
import {
  mkdir,
  realpath,
  readFile,
  readdir,
  rename,
  stat,
  statfs,
  writeFile,
  mkdtemp,
  rm,
} from 'node:fs/promises'
import { createHash } from 'node:crypto'
import { check, exec, pool, trapSignals } from './src/process.mjs'
import { config } from './src/config.mjs'

const fingerprint = (x) => createHash('sha256').update(JSON.stringify(x)).digest('hex')
async function stamp(file) {
  const s = await stat(file, { bigint: true })
  check(s.isFile(), 'expected a regular file ' + file)
  return [s.dev, s.ino, s.size, s.mtimeNs, s.ctimeNs].map(String)
}
async function included(path) {
  if (!(await stat(path)).isDirectory()) {
    check(path.endsWith('.gguf'), 'expected model directory or GGUF file')
    const base = basename(path)
    const split = base.match(/^(.*-)\d{5}-of-(\d{5})\.gguf$/)
    if (!split) return [path]
    return Array.from({ length: +split[2] }, (_, i) =>
      join(dirname(path), split[1] + String(i + 1).padStart(5, '0') + '-of-' + split[2] + '.gguf'),
    )
  }
  const entries = await readdir(path, { withFileTypes: true })
  const files = entries
    .filter(
      (e) => !e.isDirectory() && /\.(safetensors|json|model|tiktoken|txt|jinja|md)$|^LICENSE$/.test(e.name),
    )
    .map((e) => join(path, e.name))
    .sort()
  check(
    files.some((f) => f.endsWith('.safetensors')),
    'expected top-level safetensors',
  )
  return files
}
async function main() {
  const { values: v } = parseArgs({
    options: {
      config: { type: 'string' },
      root: { type: 'string' },
      out: { type: 'string' },
      engine: { type: 'string', multiple: true },
      jobs: { type: 'string' },
    },
  })
  const jobs = Number(v.jobs ?? 4)
  check(
    v.root && v.config && v.out && v.engine?.length && Number.isInteger(jobs) && jobs >= 1 && jobs <= 16,
    'node stage-models.mjs --config matrix.json --root CACHE --out NEW_CONFIG --engine fastq4 [--jobs 4]',
  )
  const cfg = config(JSON.parse(await readFile(v.config, 'utf8')))
  const root = resolve(v.root)
  const refs = []
  for (const id of new Set(v.engine)) {
    const e = cfg.engines.find((e) => e.id === id)
    check(e?.model, 'missing configured model ' + id)
    refs.push([e, 'model'])
    if (e.fp8) refs.push([e, 'fp8'])
    if (e.draft) refs.push([e, 'draft'])
    for (const t of cfg.paths.filter((t) => t.id === id))
      for (const k of ['model', 'draft', 'tokenizer', 'mtpFile']) if (t[k]) refs.push([t, k])
  }
  const sources = new Map()
  for (const [obj, key] of refs) {
    const path = obj[key]
    if (sources.has(path)) continue
    const files = await included(path)
    const isFile = files.includes(path)
    const parent = isFile ? dirname(path) : path
    const rel = relative(parent, root)
    check(rel === '..' || rel.startsWith('..' + sep), 'use a cache outside the model directory')
    const inventory = await Promise.all(files.map(async (f) => [basename(f), await stamp(f)]))
    const id = fingerprint([parent, inventory])
    const folder = join(root, id)
    const dest = join(folder, 'weights')
    let hit = false
    try {
      const saved = JSON.parse(await readFile(join(folder, 'ready.json'), 'utf8'))
      const actual = await Promise.all(files.map((f) => stamp(join(dest, basename(f)))))
      check(fingerprint(actual) === saved.digest, 'staged model modified, choose a new cache root')
      hit = true
    } catch (e) {
      if (e.code !== 'ENOENT') throw e
    }
    sources.set(path, { files, folder, dest: isFile ? join(dest, basename(path)) : dest, inventory, hit })
  }
  await mkdir(root, { recursive: true, mode: 0o700 })
  const actualRoot = await realpath(root)
  for (const { files } of sources.values()) {
    const rel = relative(await realpath(dirname(files[0])), actualRoot)
    check(rel === '..' || rel.startsWith('..' + sep), 'use a cache outside the model directory')
  }
  const missing = [...sources.values()].filter((x) => !x.hit)
  const need = missing.flatMap((x) => x.inventory).reduce((n, [, s]) => n + Number(s[2]), 0)
  const { bavail, bsize } = await statfs(root)
  check(!need || bavail * bsize > need + 4 * 2 ** 30, 'not enough scratch space')
  const begin = Date.now()
  console.log('Staging', missing.length, 'of', sources.size, 'models,', (need / 2 ** 30).toFixed(2), 'GiB')
  for (const x of missing) {
    const temp = await mkdtemp(join(root, '.stage-'))
    try {
      const dir = join(temp, 'weights')
      await mkdir(dir)
      await pool(x.files, jobs, (file) =>
        exec('cp', ['--reflink=auto', '--preserve=timestamps', '--', file, dir], { timeout: 1200000 }),
      )
      const outputs = await Promise.all(
        x.files.map(async (f, i) => {
          const s = await stamp(join(dir, basename(f)))
          const old = x.inventory[i][1]
          check(
            s[2] === old[2] && s[3] === old[3] && fingerprint(old) === fingerprint(await stamp(f)),
            'source changed or copy incomplete',
          )
          return s
        }),
      )
      await writeFile(join(temp, 'ready.json'), JSON.stringify({ digest: fingerprint(outputs) }))
      await rename(temp, x.folder)
      console.log(
        'Ready',
        basename(x.dest) === 'weights' ? basename(dirname(x.files[0])) : basename(x.dest),
        ((Date.now() - begin) / 1000).toFixed(1) + 's',
      )
    } catch (e) {
      await rm(temp, { recursive: true, force: true })
      throw e
    }
  }
  for (const [obj, k] of refs) obj[k] = sources.get(obj[k]).dest
  await writeFile(v.out, JSON.stringify(cfg, null, 2) + '\n', { flag: 'wx', mode: 0o600 })
  console.log('Prepared', v.out, ((Date.now() - begin) / 1000).toFixed(1) + 's')
}
trapSignals()
main().catch((e) => {
  console.error(e.message)
  process.exitCode = 1
})
