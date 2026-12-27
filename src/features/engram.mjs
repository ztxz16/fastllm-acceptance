import { lstat, mkdir, mkdtemp, readFile, stat, writeFile } from 'node:fs/promises'
import { basename, dirname, join, resolve } from 'node:path'
import { createHash } from 'node:crypto'
import { check, digest } from '../process.mjs'

// The published 1214 checkpoint lacks the CLI's derived token map. Match
// both inputs before using the Hub copy. Never touch a user's model or HOME.
const config = '8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879'
const tokenizer = 'c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b'
const expected = '8ea5de897c75d3b1a5cc7e04affa7942e46a552df83e540e9a0dd23719a2b87b'

export async function prepareEngram(path, catalog, work) {
  const meta = join(path, 'engram_meta.json')
  const local = await lstat(meta).catch((e) => {
    if (e.code !== 'ENOENT') throw e
    return undefined
  })
  const bundled = catalog && join(dirname(catalog), 'engram', 'dsv41-1214.json')
  check(local || bundled, '缺少 engram_meta.json 和 Hub 配套元数据')
  const file = local ? meta : bundled
  const info =
    local ??
    (await stat(file).catch((e) => {
      if (e.code !== 'ENOENT') throw e
      return undefined
    }))
  check(info?.isFile() && info.size > 0 && info.size <= 2 * 1024 * 1024, '缺少或无效的 engram_meta.json')
  check(
    (await digest(join(path, 'config.json'))) === config &&
      (await digest(join(path, 'tokenizer.json'))) === tokenizer,
    'Engram 配置或词表与 1214 不匹配',
  )
  const value = JSON.parse(await readFile(file, 'utf8'))
  // Canonicalize only top-level fields. The token IDs and multipliers are ordered arrays.
  const canonical = JSON.stringify(
    Object.fromEntries(
      Object.keys(value)
        .sort()
        .map((k) => [k, value[k]]),
    ),
  )
  check(createHash('sha256').update(canonical).digest('hex') === expected, 'engram_meta.json 与 1214 不匹配')
  const evidence = { sha256: expected, source: local ? 'local' : 'hub' }
  if (local) return { evidence }
  const HOME = await mkdtemp(join(work, 'engram-'))
  const cache = join(HOME, '.cache', 'fastllm', 'engram')
  await mkdir(cache, { recursive: true })
  await writeFile(join(cache, basename(resolve(path)) + '_engram_meta.json'), canonical, { flag: 'wx' })
  return { evidence, HOME }
}
