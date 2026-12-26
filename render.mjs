import { readFile, writeFile } from 'node:fs/promises'
import { html } from './src/report.mjs'
import { check } from './src/process.mjs'

const [source, output] = process.argv.slice(2)
check(source && output, 'node render.mjs report.json report.html')
const r = JSON.parse(await readFile(source, 'utf8'))
check(r.schema === 'fastllm.acceptance.v1', 'unknown report schema')
await writeFile(output, html(r), { flag: 'wx' })
