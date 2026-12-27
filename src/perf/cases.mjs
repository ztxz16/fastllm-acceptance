import { check } from '../process.mjs'

const cases = []
function add(engine, id, label, smRule) {
  cases.push({ engine, id, label, smRule })
}
// F4 needs both an approved fused recipe and matching machine instructions.
// Minima are scoped to the particular operation and shape, not the whole model.
function rule(path, level, kernels, extra = {}) {
  return { path, level, kernels, max: kernels.length, ...extra }
}
const q4 = (...args) => add('fastq4', ...args)
const gdn = (n) =>
  n === 1 ? 'GatedDeltaRuleBatchFromConvBaTransposed' : 'GatedDeltaRuleSequenceFromConvBaTransposed'
q4('gdn-prefill', 'GDN · 67 行预填充', () => rule('卷积与后处理', 3, ['GdnConvPostConvExactHalf128Kernel']))
for (const n of [1, 2, 4, 8]) {
  q4('gdn-' + n, 'GDN · ' + n + ' 行', () => rule('递归与状态更新', 3, [gdn(n)]))
}
for (const n of [1, 2, 4, 8]) {
  q4('moe-iq3-' + n, 'IQ3_XXS MoE · ' + n + ' 行', () =>
    rule(
      n === 1 ? 'KBatch 单行' : 'KBatch 分组',
      2,
      n === 1
        ? ['QuantizeQ8', 'KBatchSingleGateQuant', 'KBatchSingleDown', 'Q8Reduce']
        : ['KBatchPrepare', 'KBatchGroupedGateQuant', 'KBatchGroupedDown', 'Q8Reduce'],
      { format: 'ggml_type18E', typed: ['GateQuantI', 'KBatchSingleDownI', 'KBatchGroupedDownI'] },
    ),
  )
}
for (const dtype of ['fp8', 'nvfp4'])
  for (const n of [1, 2, 4, 8]) {
    const prefix = n > 1 ? 'SmallBatch' : ''
    q4('indexed-' + dtype + '-' + n, dtype.toUpperCase() + ' MoE · ' + n + ' 行', () =>
      rule('门控融合与归约融合', 3, [prefix + 'TopKSwigluIndexed', prefix + 'TopKDownReduceIndexed'], {
        format: dtype === 'fp8' ? 'FP8E4M3' : 'NVFP4Block16',
        single: n === 1,
      }),
    )
  }
for (const length of [8195, 65539]) {
  const select = length === 8195 ? 'QSARadixSelectCompactRegFused' : 'QSARadixSelectStreamFused'
  q4('qsa-' + length, 'QSA · ' + (length === 8195 ? '8K' : '64K'), (sm) =>
    sm >= 80
      ? rule('拆键与异步拷贝', 2, ['SplitCompressedKeys', 'ScorePrefillSplitCpAsync', select], {
          asm: ['ScorePrefillSplitCpAsync', 'HMMA', 'LDGSTS'],
        })
      : sm >= 75
        ? rule('分块打分', 2, ['ScorePrefillHmma', select], { asm: ['ScorePrefillHmma', 'HMMA'] })
        : rule('四头打分', 2, ['ScoreFourHead', select]),
  )
}
for (const n of [4, 8, 16]) {
  q4('attention-' + n, 'FP16 Attention · 8K × ' + n, (sm) =>
    sm < 75
      ? rule('cuBLAS 回退', 1, ['ImplicitAttentionMask', 'SoftmaxKernelInner1'], { external: true, max: 6 })
      : rule(
          'FlashInfer Q' + (sm === 75 ? 32 : 64),
          3,
          ['SinglePrefillWithKVCacheKernel', 'MergeStatesLargeNumIndexSetsKernel', 'ToHnd'],
          { tile: sm === 75 ? 32 : 64, asm: ['SinglePrefillWithKVCacheKernel', 'HMMA'] },
        ),
  )
}
for (const [key, stage, n] of [
  ['prefill-64', '预填充 64', 8],
  ['decode-1', '解码 1', 1],
  ['verify-4', '验证 4', 4],
])
  q4('mini-' + key, '双层递归 · ' + stage, () =>
    rule('共享工作区', 3, [gdn(n), gdn(n)], { copies: 1, repeats: n === 8 ? 8 : 1 }),
  )

for (const n of [4, 64])
  add('fastnano', 'attention-' + n + '-x-4K', '稀疏注意力 · 4K × ' + n, (sm) =>
    rule(n === 4 ? '分块验证' : sm < 80 ? '共享内存预填充' : '分块预填充', 2, [
      'SparseCache',
      n === 4 || sm < 80 ? 'TiledIndex' : 'PrefillIndex',
      'SelectPositions',
      n === 4 ? 'AttentionTiles' : sm < 80 ? 'SharedAttention' : 'PrefillAttention',
      'AttentionMerge',
    ]),
  )
add('fastnano', 'MoE-64-x-top-10', 'MXFP4 MoE · 64 行 Top-10', (sm) =>
  rule(
    '分组专家',
    sm === 75 ? 2 : 3,
    sm === 75
      ? ['PackLatent', 'TensorExpertILb1', 'IndexTiny', 'TensorExpertILb0']
      : ['TensorExpertILb1', 'TensorExpertILb0'],
    sm >= 75 ? { asm: ['TensorExpertILb1', 'HMMA'] } : {},
  ),
)
for (const dtype of ['q4k', 'iq3'])
  for (const n of [1, 4, 32, 256]) {
    const tile = n === 256 || (n === 32 && dtype === 'iq3')
    const kernel = tile ? '4tileI' : dtype === 'q4k' ? '9packedDotI' : '3dotI'
    add('fastmuse', dtype + '-' + n, (dtype === 'q4k' ? 'Q4_K' : 'IQ3_XXS') + ' 投影 · ' + n + ' 行', () =>
      rule(tile ? '分块投影' : dtype === 'q4k' ? '打包点积' : '通用点积', 3, [kernel], {
        format: dtype === 'q4k' ? 'gguf4TypeE12E' : 'gguf4TypeE18E',
        asm: tile ? [kernel, 'HMMA'] : undefined,
      }),
    )
  }
for (const n of [4, 8, 16])
  add('fastdsv41', 'mxfp4-' + n, 'MXFP4 MoE · ' + n + ' 行 Top-6', (sm) =>
    sm >= 80
      ? rule('分组 MMA', 3, ['GateMmaBatch', 'DownMmaBatch'], { asm: ['GateMmaBatch', 'HMMA'] })
      : rule('分组 SIMT', 3, ['GateReuse', 'DownReuse']),
  )

for (const n of [1, 8])
  add('fasthy4flash', 'residual-' + n, '混元 · 残差与 iHC · ' + n + ' 行', () =>
    rule('归一化、残差与 iHC 投影', 3, ['residualDot']))
add('fasthy4flash', 'ihc-37', '混元 · iHC · 37 行', () => rule('分块投影与尾行', 3, ['hyperDotTile']))
add('fasthy4flash', 'router-8', '混元 · 路由 · 8 行', () => rule('偏置与专家选择', 3, ['topRoutes']))

export const suites = (engine) => cases.filter((t) => t.engine === engine)
export const workload = 'cuda-graph-v1'
function percentile(samples, q) {
  const ordered = [...samples].sort((a, b) => a - b)
  return ordered[Math.round((ordered.length - 1) * q)]
}
export function parsePerf(stdout, engine, sm, physical) {
  const lines = stdout.trim().split(/\r?\n/)
  check(lines.filter((s) => s === 'QA_DONE').length === 1, 'benchmark did not finish')
  const specs = suites(engine)
  const records = lines.filter((s) => s.startsWith('QA_PERF '))
  check(specs.length && records.length === specs.length, 'missing or extra workload ' + engine)
  const rounds = new Map()
  for (const line of lines.filter((s) => s.startsWith('QA_ROUND'))) {
    const [tag, id, ...values] = line.split(' ')
    check(
      tag === 'QA_ROUND' &&
        engine === 'fastdsv41' &&
        specs.some((s) => s.id === id) &&
        values.length === 3 &&
        values.every(Boolean),
      'unknown rounding record',
    )
    if (!rounds.has(id)) rounds.set(id, [])
    rounds.get(id).push(values.map(Number))
  }
  if (engine === 'fastq4')
    check(
      lines.some((l) => l.endsWith('sealed=1 replays=19 denied=0 PASS')),
      'missing strict replay',
    )
  return specs.map((spec) => {
    const hits = records.filter((s) => s.startsWith('QA_PERF ' + spec.id + ' '))
    check(hits.length === 1, 'missing or duplicate workload ' + spec.id)
    return parseCase(hits[0].split(' ').slice(2), spec, sm, physical, rounds.get(spec.id) ?? [])
  })
}
export function parseCase(fields, { id, label, smRule, engine }, sm, physical, rounding) {
  const [real, iters, repeat, copy, clear, syms, ...numbers] = fields
  const samples = numbers.map(Number)
  const spec = smRule(sm)
  check(
    +real === physical &&
      +repeat === (spec.repeats ?? 1) &&
      Number.isSafeInteger(+iters) &&
      +iters >= 4 &&
      +iters <= 512,
    'invalid benchmark device or batch',
  )
  check(samples.length === 11 && samples.every((v) => Number.isFinite(v) && v > 0), 'invalid timing ' + id)
  check(
    [copy, clear].every((x) => /^\d+$/.test(x) && Number.isSafeInteger(+x)),
    'invalid node counts ' + id,
  )
  const kernels = syms.split(',').map((s) => {
    const [ptx, cubin, symbol, ...tail] = s.split('/')
    check(
      !tail.length &&
        /^[_$a-zA-Z0-9.]+$/.test(symbol ?? '') &&
        +cubin === physical &&
        Number.isSafeInteger(+ptx) &&
        +ptx > 0,
      'invalid kernel identity ' + id,
    )
    const library = !!(spec.external && /cutlass|cublas|gemm/i.test(symbol))
    check(library || +ptx === sm, 'unexpected virtual architecture ' + s)
    return { symbol, ptx: +ptx, cubin: +cubin, library }
  })
  const issues = []
  const available = kernels.filter((k) => !k.library).map((k) => k.symbol)
  for (const required of spec.kernels) {
    const i = available.findIndex((k) => k.includes(required))
    if (i < 0) issues.push('缺少 ' + required)
    else available.splice(i, 1)
  }
  const typed = spec.typed ? kernels.filter((k) => spec.typed.some((key) => k.symbol.includes(key))) : kernels
  if (
    spec.format &&
    ((spec.typed && typed.length !== 2) || !typed.every((k) => k.symbol.includes(spec.format)))
  )
    issues.push('精度不匹配')
  if (spec.single && kernels.some((k) => k.symbol.includes('SmallBatch'))) issues.push('单行路径退化')
  if (spec.tile && !kernels.some((k) => k.symbol.includes('ELj' + spec.tile + 'ELj1E')))
    issues.push('Attention 分块不匹配')
  if (spec.external && kernels.filter((k) => k.library).length < 2) issues.push('缺少库函数')
  if (spec.external && available.length) issues.push('回退路径出现额外引擎算子')
  if (kernels.length > spec.max) issues.push('Kernel 超预算 ' + kernels.length + '/' + spec.max)
  if (+copy !== (spec.copies ?? 0) || +clear !== 0) issues.push('额外拷贝或清零')
  check(
    rounding.every((v) => engine === 'fastdsv41' && v.length === 3 && v.every(Number.isFinite)),
    'invalid rounding record ' + id,
  )
  const us = percentile(samples, 0.5)
  const mad =
    percentile(
      samples.map((v) => Math.abs(v - us)),
      0.5,
    ) / us
  return {
    id,
    label,
    path: spec.path,
    us,
    mad,
    p90: percentile(samples, 0.9),
    samples,
    iters: +iters,
    replays: +repeat,
    copies: +copy,
    clears: +clear,
    kernels,
    launches: kernels.length * +repeat,
    rounding,
    issues,
    level: issues.length ? 0 : spec.level,
    expected: spec.asm && spec.level === 3 ? 4 : spec.level,
    asm: spec.asm,
  }
}
