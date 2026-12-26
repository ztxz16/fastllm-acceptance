import { check, exec } from '../process.mjs'
import { tree, fresh, custom, nativeTargets } from './build.mjs'
import { libraryEnv } from '../images.mjs'

const suite = {
  fastq4: [
    ['numeric', 'GPU', 'GDN、三种 MoE、QSA、Attention、稀疏 KV 与严格回放'],
    [
      'verify',
      'GPU',
      'MTP 选宽、DFlash 拒绝采样、掩码与 QSA 回滚',
      'DFlash2 rejection, target masks, ties and QSA rollback OK',
    ],
    ['mtp-shards', 'GPU', '单卡模拟 2 / 4 个不等宽 TP 分片、MTP 采样与验证'],
    ['memory', 'CPU', '分配拦截、内存池与跨线程复用', 'concurrent borrows='],
  ],
  fastnano: [
    ['test_kernels', 'GPU', '稀疏注意力、分组专家、递归、混推路由', 'PASS fastnano'],
    ['nano-policy', 'CPU', '1～64 路草稿和回滚预算', 'PASS fastnano batch 1..64'],
    ['test_guard', 'CPU', '分配拦截与后台线程', 'PASS allocation guard'],
  ],
  fastmuse: [
    ['test_gglinear', 'GPU', 'GGUF 投影、嵌入及预填充'],
    ['test_contracts', 'CPU', 'DFlash2 分档、前缀和工作区'],
    ['test_guard', 'CPU', '分配拦截与后台线程', 'PASS allocation guard'],
  ],
  fastdsv41: [
    ['grouped_test', 'GPU', '分组专家、SwiGLU、量化和路由顺序', 'OK CUDA grouped vs independent CPU'],
    ['dspark-policy', 'CPU', 'DSpark 单卡和混合 TP 选宽', 'PASS dspark hybrid TP 2..7'],
    ['verify_pipeline_test', 'CPU', '验证流水线、分片及调度'],
    ['pool_test', 'CPU', '外部分配入池、封存和跨线程归还'],
  ],
  fasthy4flash: [
    ['test_host', 'CPU', '混元专家主存计算'],
    ['test_host_isa', 'CPU', '主机指令集分派'],
    ['pool_test', 'CPU', '主存池与封存'],
    ['chat_test', 'CPU', '聊天模板与消息格式'],
    ['launch_test', 'CPU', '混推预算、并行与 DFly2.1 规划'],
    ['grouped_test', 'GPU', '混元分组专家、注意力与投影'],
  ],
  runtime: [
    ['draft', 'CPU', '统计窗口、前缀因果性和成本拟合'],
    ['pages', 'CPU', 'KV 换入换出、回滚及专家映射'],
    ['memory_budget', 'CPU', '借还、工作区与无分配恢复', 'PASS memory budget'],
  ],
}
const widths = [1, 2, 4, 8]
export const numericCases = [
  'gdn-prefill',
  ...Array.from({ length: 8 }, (_, i) => 'gdn-' + (i + 1)),
  ...['iq3', 'fp8', 'nvfp4'].flatMap((p) => widths.map((r) => 'moe-' + p + '-' + r)),
  ...['fp8', 'nvfp4'].flatMap((p) => widths.map((r) => 'indexed-' + p + '-' + r)),
  'qsa-8195',
  'qsa-65539',
  'attention-4',
  'attention-8',
  'attention-16',
  'sparse-kv',
  'strict-replay',
]
function requiredErrors(key) {
  if (key === 'gdn-prefill') return ['q', 'k', 'kBeta', 'vBeta', 'g', 'history']
  if (key.startsWith('gdn-')) return key === 'gdn-1' ? ['y', 's'] : ['y', 's', 'prefix']
  if (key.startsWith('moe-')) return ['y']
  if (key.startsWith('indexed-')) return ['y', 'zero']
  if (key.startsWith('attention-')) return ['softmax']
  return []
}
export function parseNumeric(stdout) {
  const lines = stdout.trim().split(/\r?\n/)
  check(lines.at(-1) === 'L1_DONE', 'incomplete native suite')
  const cases = {}
  for (const key of numericCases) {
    const hits = lines.filter((l) => l.startsWith(key + ' '))
    check(hits.length === 1 && hits[0].endsWith(' PASS'), 'missing or duplicate evidence ' + key)
    const proof = hits[0].slice(key.length + 1, -5)
    check(proof && !/\b(nan|inf)\b/i.test(proof), 'invalid result ' + key)
    if (!/^moe-(fp8|nvfp4)/.test(key)) {
      const graphs = proof.match(/\bgraph=\w+ nodes=[1-9]\d*\b/g)
      check(graphs?.length === (key === 'strict-replay' ? 8 : 1), 'graph missing ' + key)
    }
    if (key === 'strict-replay') check(proof.endsWith('sealed=1 replays=19 denied=0'), 'strict proof missing')
    if (key === 'sparse-kv')
      check(proof.endsWith('hits=6 misses=7 evictions=3'), 'sparse KV evidence missing')
    for (const field of requiredErrors(key)) {
      const values = proof
        .split(' ')
        .filter((value) => value.startsWith(field + '='))
        .map((value) => value.slice(field.length + 1))
      check(
        values.length === (/^gdn-\d/.test(key) ? 2 : 1) &&
          values.every(
            (s) => s && Number.isFinite(Number(s)) && (field === 'zero' ? Number(s) === 0 : Number(s) >= 0),
          ),
        'invalid error ' + key + ' ' + field,
      )
    }
    cases[key] = proof
  }
  return cases
}
export async function runUnit(r, bin, env) {
  const stdout = await exec(bin.bin, r.name === 'numeric' ? [String(r.sm)] : [], { env, timeout: 30000 })
  const data = { sha256: bin.sha256, cached: bin.cached }
  if (r.name === 'numeric') data.cases = parseNumeric(stdout)
  else {
    const expected = suite[r.engine].find((v) => v[0] === r.name)[3]
    if (expected) check(stdout.includes(expected), 'missing proof: ' + expected)
    data.proof = stdout.trim().slice(-800) || 'exit 0'
  }
  return data
}

export function unitRows(cfg, add) {
  const rows = []
  const ids = cfg.engines.map((e) => e.id)
  for (const id of [...ids, 'runtime']) {
    check(Object.hasOwn(suite, id) && (id !== 'runtime' || !ids.includes(id)), 'missing L1 adapter: ' + id)
    for (const [name, device, label] of suite[id]) rows.push(add('unit', { name, device, label, engine: id }))
  }
  return rows
}

// Prepare native fixtures on the bounded CPU queue. Run host tests without
// exposing GPUs. Device tests wait for the same UUID lock as the CUDA probes.
export function enqueueUnits(cfg, work, sm, rows, cpu, binaries, test) {
  for (const e of cfg.engines) {
    check(e.targets.includes(sm), 'L1 requires a matching physical target for ' + e.id)
    const own = rows.filter((r) => r.engine === e.id || (r.engine === 'runtime' && e === cfg.engines[0]))
    const native = own.filter((r) => r.name.startsWith('test_') || r.name.endsWith('_test'))
    const groups = [
      ...(native.length ? [native] : []),
      ...own.filter((r) => !native.includes(r)).map((r) => [r]),
    ]
    for (const group of groups)
      cpu.push(async () => {
        try {
          const t = await tree(cfg, e, sm)
          await fresh(t, work)
          const artifacts =
            group === native
              ? await nativeTargets(
                  t,
                  group.map((r) => r.name),
                  cfg,
                )
              : [await custom(t, cfg, work, group[0].name)]
          for (const [i, r] of group.entries()) {
            const bin = artifacts[i]
            if (r.device === 'GPU') binaries.set(r, bin)
            else await test(r, () => runUnit(r, bin, { ...libraryEnv(cfg, sm), CUDA_VISIBLE_DEVICES: '' }))
          }
        } catch (err) {
          for (const r of group)
            if (r.status === 'PENDING')
              await test(r, () => {
                throw err
              })
        }
      })
  }
}
