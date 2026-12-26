import { existsSync } from 'node:fs'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { resolve, join } from 'node:path'

const local = fileURLToPath(new URL('../../', import.meta.url))
const isHub = (dir) =>
  existsSync(join(dir, 'spec/engine.v1.schema.json')) && existsSync(join(dir, 'package.json'))
const root =
  process.env.FASTLLM_HUB_DIR ||
  [process.cwd(), join(local, 'fastllm-hub'), join(local, 'fastllm-hub-dev')].find(isHub)
if (!root || !isHub(root)) throw Error('Set FASTLLM_HUB_DIR to the Hub checkout')
export const hubRoot = resolve(root)
export const fromHub = (path) => pathToFileURL(resolve(hubRoot, path))
export const runtime = resolve(process.env.FASTLLM_RUNTIME_DIR || join(hubRoot, '..', 'fastllm-runtime'))
