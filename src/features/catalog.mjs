import { readFile, stat } from 'node:fs/promises'
import { basename, dirname, join } from 'node:path'
import { check, digest } from '../process.mjs'
import { fingerprint } from '../hub.mjs'
import { capabilities } from './matrix.mjs'

// The catalog defines the denominator. The matrix supplies locations, never exemptions.
const policies = {
  fastq4: {
    family: 'qwen4',
    models: { fastq4: 'model', 'fastq4-fp8': 'fp8' },
    tool: '强制或自动调用',
    media: '原生图像与视频帧需兼容模式和视觉权重',
    parallel: 'TP、PP 需兼容模式',
    tier: '单卡兼容模式',
    draft: 'MTP / DFlash2，原生另有 DSpine2',
  },
  fastnano: {
    family: 'nemo_nano',
    models: { fastnano: 'model' },
    tool: '强制或自动调用',
    media: '原生图像需预留视觉行',
    parallel: 'TP、PP，PP 禁用 MTP',
    tier: '分层 KV',
    draft: 'MTP 1–3，可退回普通解码',
  },
  fastmuse: {
    family: 'muse_glimmer',
    models: { fastmuse: 'model' },
    tool: 'ATEM 自动调用',
    media: '原生图像与视频需媒体组件',
    parallel: 'Hub 单卡，原生 TP 依赖 P2P 和权重',
    tier: '仅显存窗口 KV',
    draft: 'DFlash2，Hub 自动档 0 / 3 / 7',
  },
  fastdsv41: {
    family: 'deepseek_v41',
    models: { fastdsv41: 'model' },
    tool: 'DSML 自动调用',
    media: '原生 1214 RGB8，DP=1，关闭分层 KV',
    parallel: 'TP、PP，EP 与 DP 有布局限制',
    tier: 'FP4 / FP8 / BF16',
    draft: 'DSpark，宽度受布局限制',
  },
  fasthy4flash: {
    family: 'hy_v4_flash',
    models: { fasthy4flash: 'model' },
    tool: '强制调用需关闭思考',
    media: '图像需视觉构建、单路、关闭历史与草稿',
    parallel: 'TP、PP，另有 EP / DP',
    tier: '区分原生 MLA 与展开 KV',
    draft: 'DFly2.1，单路贪心，无 PP 或图片',
  },
}

export const core = [
  'identity',
  'auto',
  'start',
  'penalties',
  'chat',
  'stream',
  'tools',
  'prefix',
  'parallel',
  'cancel',
  'metrics',
  'stop',
]
export const profiles = {
  auto: {},
  parallel: { context: 4096, concurrency: 2, prefix_cache: 'on', speculative: 'off' },
  vision: { context: 4096, concurrency: 1, vision: 'on', prefix_cache: 'off', speculative: 'off' },
  stress: {
    context: 2048, chunk: 256, concurrency: 32, prefix_cache: 'off',
    speculative: 'mtp', threshold: 'auto', memory: 'strict', offload: 'deny',
  },
  long: { context: 34816, concurrency: 1, prefix_cache: 'off', speculative: 'off', memory: 'strict', offload: 'deny' },
  combined: {
    context: 34816, concurrency: 32, prefix_cache: 'off',
    speculative: 'mtp', threshold: 'auto', memory: 'strict',
  },
}
const read = async (p) => JSON.parse(await readFile(p, 'utf8'))

export async function inventory(cfg) {
  const { catalog, sources } = cfg.features
  const dir = dirname(catalog)
  const [models, drafts, plugins] = await Promise.all(
    [catalog, join(dir, 'drafts.json'), join(dir, 'plugins.json')].map(read),
  )
  check(
    Array.isArray(models) && models.length && Array.isArray(drafts) && Array.isArray(plugins),
    'invalid Hub catalog',
  )
  for (const p of plugins)
    check(
      typeof p.engine === 'string' &&
        Array.isArray(p.capabilities) &&
        p.capabilities.every((x) => typeof x === 'string'),
      'invalid media plugin',
    )
  const seen = new Set()
  for (const m of [...models, ...drafts]) {
    check(
      /^[a-z][a-z0-9-]*$/.test(m.id) &&
        !seen.has(m.id) &&
        typeof m.family === 'string' &&
        typeof m.quant === 'string' &&
        typeof m.name === 'string' &&
        /^[a-f0-9]{40}$/.test(m.revision) &&
        Array.isArray(m.files) &&
        m.files.length,
      'invalid or duplicate model ' + m.id,
    )
    seen.add(m.id)
    const names = new Set()
    for (const f of m.files) {
      check(
        f.name &&
          basename(f.name) === f.name &&
          !/[\\/:]/.test(f.name) &&
          !['.', '..'].includes(f.name) &&
          !names.has(f.name) &&
          /^[a-f0-9]{64}$/.test(f.sha256) &&
          Number.isSafeInteger(f.size) &&
          f.size > 0,
        'invalid model file in ' + m.id,
      )
      names.add(f.name)
    }
  }
  const specs = new Map()
  const items = []
  for (const m of models) {
    const engine = Object.keys(policies).find((key) => policies[key].family === m.family)
    const policy = policies[engine]
    const field = policy && Object.hasOwn(policy.models, m.id) && policy.models[m.id]
    const e = cfg.engines.find((x) => x.id === engine)
    const item = {
      id: m.id,
      family: m.family,
      name: m.name,
      quant: m.quant,
      revision: m.revision,
      engine: engine ?? 'unknown',
      targets: e?.targets ?? [],
      required: [...core],
    }
    if (!field) item.blocked = '缺少此模型的启动与验收规则'
    else {
      if (!specs.has(engine)) {
        const path = join(sources, engine, 'acceptance.json')
        const spec = await read(path).catch((err) => {
          if (err.code !== 'ENOENT') throw err
          return null
        })
        if (!spec) {
          item.blocked = '缺少引擎能力清单 ' + engine + '/acceptance.json'
          item.support = capabilities(item)
          items.push({ item, model: m })
          continue
        }
        check(spec.engine === engine && spec.family === m.family, 'manifest and catalog disagree for ' + m.id)
        specs.set(engine, { spec, hash: await digest(path) })
      }
      const { spec, hash } = specs.get(engine)
      const { tool, media, parallel, tier, draft } = policy
      const limits = { tool, media, parallel, tier, draft }
      const sm = Object.keys(spec.targets).map(Number)
      Object.assign(item, {
        manifest: hash,
        native: spec.models,
        sm,
        primary: spec.primary,
        profiles: spec.targets,
        windows: spec.windows,
        limits,
        declared: spec.features,
      })
      if (engine === 'fasthy4flash' && m.quant !== 'GGUF') item.required.push('vision')
      if (!e?.[field]) item.blocked = '矩阵没有提供权重位置'
      if (e?.targets.some((n) => !sm.includes(n))) item.blocked = '矩阵指定了清单外的 SM'
    }
    item.support = capabilities(item)
    items.push({
      item,
      model: m,
      path: field ? e?.[field] : undefined,
      engine: e,
      library: specs.get(engine)?.spec.library,
    })
  }
  return {
    items,
    drafts,
    view: {
      schema: 'fastllm.features.v1',
      catalog: await digest(catalog),
      models: items.map((x) => x.item),
      drafts: drafts.map(({ id, name, revision, family }) => ({ id, name, revision, family })),
      plugins: plugins.map(({ engine, capabilities }) => ({ engine, capabilities })),
    },
  }
}

export async function verifyWeights(entry, draft = false) {
  const { model, path } = entry
  // Match the full file inventory and hash metadata. Do not read hundreds of GB of tensors twice.
  check(
    model.files.some((f) => f.name.endsWith('.safetensors')) &&
      (draft || model.files.some((f) => f.name.endsWith('.index.json'))) &&
      model.files.some((f) => ['config.json', 'params.json'].includes(f.name)),
    'incomplete model manifest',
  )
  const files = model.files.toSorted(
    (a, b) => Number(!a.name.endsWith('.index.json')) - Number(!b.name.endsWith('.index.json')),
  )
  for (const f of files) {
    const file = join(path, f.name)
    const info = await stat(file, { throwIfNoEntry: false })
    check(info?.isFile() && info.size === f.size, '权重文件缺失或大小不符 ' + f.name)
    if (draft || !f.name.endsWith('.safetensors'))
      check((await digest(file)) === f.sha256, (draft ? '草稿版本不符 ' : '元数据版本不符 ') + f.name)
  }
  return {
    fingerprint: await fingerprint(path),
    revision: model.revision,
    files: model.files.length,
    verification: draft ? 'full-sha256' : 'metadata-sha256+shard-sizes',
  }
}

export function checkCatalog(expected, observed) {
  const actual = observed.filter((m) => !m.draft && !m.imported)
  check(
    actual.length === expected.models.length &&
      expected.models.every((m) =>
        actual.some(
          (a) =>
            a.id === m.id &&
            a.family === m.family &&
            a.engine === m.engine &&
            a.quant === m.quant &&
            (a.local || a.revision === m.revision),
        ),
      ),
    'Hub 运行目录与验收目录不一致',
  )
}

export function checkRequired(row, item) {
  const missing = item.required.filter((k) => row.data?.checks?.[k]?.status !== 'PASS')
  check(!missing.length, item.id + ' 必测项未通过 ' + missing.join(', '))
}

export function checkCoverage(view, rows, selected) {
  const expected = view.models.filter((m) => !selected || m.id === selected)
  check(expected.length > 0, 'unknown model ' + selected)
  const missing = []
  for (const item of expected) {
    const hits = rows.filter((x) => x.kind === 'feature' && x.name === item.id)
    if (
      hits.length !== 1 ||
      item.blocked ||
      hits[0].engine !== item.engine ||
      !item.targets.includes(hits[0].sm) ||
      (item.primary && item.primary !== hits[0].sm) ||
      hits[0].data?.checks?.identity?.revision !== item.revision ||
      hits[0].status !== 'PASS'
    )
      missing.push(item.id)
    else checkRequired(hits[0], item)
  }
  check(!missing.length, '必测模型未通过或缺少证据 ' + missing.join(', '))
}
