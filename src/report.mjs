import { heatmap } from './perf/view.mjs'
import { featureView } from './features/matrix.mjs'

const esc = (value) =>
  String(value)
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
const fmt = (n) => (Number.isFinite(n) ? n.toFixed(1) : '—')
const names = {
  fastq4: 'FastQ4',
  fastnano: 'FastNano',
  fastmuse: 'FastMuse',
  fastdsv41: 'FastDSV41',
  fasthy4flash: 'FastHY4Flash',
  runtime: 'Runtime',
}
const engine = (id) => esc(names[id] ?? id)
const modes = { hybrid: '混推', gpu: '纯 GPU', shortage: '拒绝启动' }
const badge = (state, label) => `<span class="tag ${esc(state)}">${esc(label ?? state)}</span>`
const join = (arr) => arr.join('')
const yes = (row) => row.status === 'PASS'
const details = (summary, desc) => `<details><summary>${summary}</summary><pre>${esc(desc)}</pre></details>`
const rowLabel = (t) =>
  [
    t.kind === 'unit' && t.engine,
    t.model,
    t.name ?? t.engine,
    t.sm && 'SM' + t.sm,
    t.freeMiB && t.freeMiB + ' MiB',
    t.gpu != null && 'GPU ' + t.gpu,
    t.kind,
    t.ms != null && t.ms + ' ms',
  ]
    .filter(Boolean)
    .join(' · ')
const section = (name, hint, content) =>
  `<section><h2>${name}</h2><p>${hint}</p><div class="scroll">${content}</div></section>`
function table(headers, rows) {
  return `<table><thead><tr>${join(headers.map((h) => `<th>${esc(h)}</th>`))}</tr></thead><tbody>${join(rows.map((cells) => `<tr>${join(cells.map((cell) => `<td>${cell}</td>`))}</tr>`))}</tbody></table>`
}
function matrix(items, field, label, cell) {
  const sms = [...new Set(items.map((r) => r.sm))].sort((a, b) => a - b)
  const ids = [...new Set(items.map((r) => r[field]))]
  return table(
    ['项目', ...sms.map((n) => 'SM' + n)],
    ids.map((id) => [
      label(id),
      ...sms.map((sm) => {
        const r = items.find((r) => r[field] === id && r.sm === sm)
        if (!r) return '<span class="sub">未列入</span>'
        if (!yes(r)) return badge(r.status)
        return cell(r)
      }),
    ]),
  )
}

function stressView(row) {
  const data = row.data
  const rate = v => Number.isFinite(v) ? fmt(v) + '%' : '—'
  const loads = [['长输入', data?.longLoad], ['并发', data?.stressLoad], ['组合场景', data?.combinedLoad]]
    .filter(([, load]) => load?.loadMs)
    .map(([name, load]) => name + '启动 ' + fmt(load.loadMs / 1000) + ' 秒')
  const rows = [
    ...(data?.bursts ?? []).map(b => [
      esc(b.concurrency) + ' 路 · 严格模式 MTP',
      '峰值 ' + esc(b.peak),
      fmt(b.ms),
      fmt(b.tokensPerSecond) + ' 输出',
      rate(b.change),
      b.delta ? '接受 ' + esc(b.delta.accepted) + ' / ' + esc(b.delta.proposed) +
        ' · 批量回放 ' + esc(b.delta.replays) : '未确认',
    ]),
    ...(data?.long ?? []).map(l => [
      esc(l.size / 1024) + 'K · 单卡严格模式',
      esc(l.input) + ' tokens',
      fmt(l.ms),
      fmt(1000 * l.input / l.ms) + ' 输入',
      rate(l.change),
      l.retrieved ? '找回开头编号 · 图回放 ' + esc(l.graphRows ?? '—') + ' 行' : '未确认',
    ]),
  ]
  return section('FastQ4 NVFP4 压力验收 · ' + badge(row.status),
    (loads.length ? loads.join('，') + '。' : '') +
    '吞吐按请求起止时间计算，包含预填充与返回。并发峰值来自 Hub，回放增量来自引擎。短请求使用重复数字检查串流，速度仅供同场景对照。',
    table(['场景', '实际负载', '耗时 ms', '端到端 tok/s', '较基线', '执行证据'], rows))
}
function numericTable(cases) {
  const groups = [
    ['GDN 预填充', '67 行 · 卷积及历史', /^gdn-prefill$/],
    ['GDN 解码与验证', '1～8 行 · 输出及状态', /^gdn-\d/],
    ['MoE · IQ3_XXS', '1 / 2 / 4 / 8 行 · KBatch', /^moe-iq3-/],
    ['MoE · FP8', '1 / 2 / 4 / 8 行 · 分组入口', /^moe-fp8-/],
    ['MoE · NVFP4', '1 / 2 / 4 / 8 行 · 分组入口', /^moe-nvfp4-/],
    ['MoE · FP8', '1 / 2 / 4 / 8 行 · 设备索引与变权回放', /^indexed-fp8-/],
    ['MoE · NVFP4', '1 / 2 / 4 / 8 行 · 设备索引与变权回放', /^indexed-nvfp4-/],
    ['QSA 索引', '8,195 / 65,539 · 逐项比较', /^qsa-/, '索引一致'],
    ['滑窗注意力', '4 / 8 / 16 行 · 掩码与 Softmax', /^attention-/],
    ['稀疏 KV', '命中、迁移与淘汰', /^sparse-kv$/, 'K / V 字节一致'],
    ['严格模式', '双层递归 · 8 种宽度 · 19 次回放', /^strict-replay$/, '封存后 0 次拦截'],
  ]
  return section(
    'FastQ4 数值与回放 · ' + Object.keys(cases).length + ' 例',
    '用小张量直接调用当前实卡的生产算子，对照 CPU 参考值。误差列为最大绝对误差。图回放以实际核函数为证，分组入口的通过结果仅覆盖该入口。',
    table(
      ['路径', '输入与对照', '通过', 'CUDA Graph', '误差或判据'],
      groups.map(([name, shape, re, check]) => {
        const rows = Object.entries(cases).filter(([id]) => re.test(id))
        const graphs = rows.filter(([, s]) => s.includes('graph=')).length
        const errors = rows.flatMap(([, s]) =>
          Array.from(s.matchAll(/\b(?!nodes\b)\w+=([\d.eE+-]+)(?= |$)/g), (m) => Number(m[1])),
        )
        return [
          name,
          shape,
          rows.length,
          graphs ? graphs + ' 例' : '未测',
          check ?? (errors.length ? Math.max(...errors).toExponential(2) : '—'),
        ]
      }),
    ) +
      details(
        '查看逐例核函数、图节点和原始误差',
        Object.entries(cases)
          .map(([id, proof]) => id + '  ' + proof)
          .join('\n'),
      ),
  )
}

export function html(r) {
  const g = r.gpu
  const perf = r.rows.filter((t) => t.kind === 'perf')
  const stress = r.rows.find(t => t.kind === 'stress')
  const cells = perf.flatMap((t) => t.data?.cases ?? [])
  const images = r.rows.filter((t) => t.kind === 'image')
  const probes = r.rows.filter((t) => t.kind === 'probe')
  const units = r.rows.filter((t) => t.kind === 'unit')
  const numeric = units.find((t) => yes(t) && t.name === 'numeric')?.data?.cases
  const pressure = r.rows.filter((t) => ['bench', 'plan'].includes(t.kind))
  const plans = images.filter(yes).reduce((n, t) => n + Object.keys(t.data.plans).length, 0)
  const pkg = r.rows.filter((t) => t.kind === 'package')
  const windows = r.rows.filter((t) => t.kind === 'windows')
  const paths = r.rows.filter((t) => t.kind === 'paths')
  const upgrades = pressure.filter((t) => t.data?.upgrade)
  const mode =
    {
      quick: r.selection?.l1 ? 'L1 算子快检' : 'L0 基础快检',
      features: '逐模型功能验收',
      advanced: 'P2 高级功能验收 · 原生 CLI',
      inventory: '能力清单 · 未启动模型',
      focused: '定向检查',
      release: '发版矩阵',
      baseline: '建立性能基线 · 不作发版放行',
      stress: r.selection?.case
        ? 'FastQ4 定向复测 · ' + ({ long: '长上下文', hybrid: '16 GiB 混推', concurrency: '高并发', combined: '32 路与 34K 上下文' }[r.selection.case] ?? '')
        : 'FastQ4 并发、长上下文与受限显存',
      perf: '算子微基准与融合检查',
      windows: 'Windows 安装检查',
      matrix: '完整配置',
    }[r.selection?.mode] ?? '验收矩阵'
  const ratio = (x, y) => (y > 0 ? esc(x) + ' / ' + esc(y) : '未触发')
  const failed = r.rows.filter((t) => ['FAIL', 'BLOCKED'].includes(t.status))
  const errors = [...r.errors, ...failed.map((t) => [rowLabel(t), t.error].join(' · '))]
  const models = r.rows.filter((t) => t.kind === 'feature')
  const advanced = r.rows.filter((t) => t.kind === 'advanced')
  const current = advanced.filter(
    (t) => !r.features?.matrix?.some((x) => x.id === t.model && x.sm === t.sm && x.evidence === 'stale'),
  )
  const graphs = current.flatMap((t) => [t.data?.auto?.graph, t.data?.fixed?.graph]).filter(Boolean)
  const reviews = current.filter(
    (t) => t.data?.comparison?.equal === false || t.data?.control?.equal === false,
  )
  const counters = perf.length && r.selection?.mode === 'perf'
    ? [
        ['引擎与 SM 组合通过', ratio(perf.filter(yes).length, perf.length)],
        [
          '算子场景通过',
          ratio(
            cells.filter((c) => c.level >= c.expected && !c.issues.length).length,
            perf.reduce((n, t) => n + t.expected, 0),
          ),
        ],
        [
          '静态指令核对',
          ratio(
            cells.filter((c) => c.asm && c.asm.slice(1).every((op) => c.instructions?.[op] > 0)).length,
            cells.filter((c) => c.asm).length,
          ),
        ],
        [
          '最大延迟增幅',
          cells.some((c) => Number.isFinite(c.change))
            ? Math.max(0, ...cells.map((c) => c.change ?? 0)).toFixed(2) + '%'
            : r.baseline
              ? '未比较'
              : '无基线',
        ],
      ]
    : windows.length
      ? [
          ['Windows 组件', windows.length],
          ['安装通过', windows.filter(yes).length],
          ['重复安装零下载', windows.filter((x) => x.data?.repeatBytes === 0).length],
          ['版本检查', windows.filter((x) => x.data?.versionChecked).length],
        ]
      : [
          ['镜像与接口', images.filter(yes).length + ' / ' + images.length],
          ['规划断言通过', plans],
          ['CUDA 探针', probes.filter(yes).length + ' / ' + probes.length],
          units.length && !pressure.length && !paths.length
            ? ['算子与策略', ratio(units.filter(yes).length, units.length)]
            : [
                '实卡生成场景通过',
                pressure.filter((t) => t.kind === 'bench' && yes(t)).length +
                  paths.filter(yes).length +
                  models.filter(yes).length,
              ],
        ]
  const inventory = r.selection?.mode === 'inventory'
  const metrics =
    r.selection?.mode === 'stress'
      ? [
          ['并发峰值', stress?.data?.bursts?.map(x => x.peak).join(' / ') || '—'],
          ['实际输入 tokens', stress?.data?.long?.map(x => x.input).join(' / ') || '—'],
          ['混推', pressure.find(t => t.expect === 'hybrid')?.status ?? '—'],
          ['失败', failed.length],
        ]
      : r.features && inventory
      ? [
          ['目录主模型', r.features.models.length],
          ['声明核对通过', ratio(r.rows.filter(yes).length, r.rows.length)],
          ['模型与 SM 组合', r.features.matrix?.length ?? '—'],
          ['待补充配置', r.features.models.filter((m) => m.blocked).length],
        ]
      : r.features && r.selection?.mode === 'features'
        ? [
            ['目录主模型', r.features.models.length],
            ['本次实测通过', ratio(models.filter(yes).length, models.length)],
            ['环境阻塞', models.filter((t) => t.status === 'BLOCKED').length],
            ['失败', models.filter((t) => t.status === 'FAIL').length],
          ]
        : r.selection?.mode === 'advanced'
          ? [
              ['路径场景通过', ratio(current.filter(yes).length, advanced.length)],
              ['环境阻塞', advanced.filter((t) => t.status === 'BLOCKED').length],
              [
                '验证整图回放',
                ratio(
                  graphs.reduce((n, g) => n + g.replays, 0),
                  graphs.reduce((n, g) => n + g.eligible, 0),
                ),
              ],
              ['输出需复核', reviews.length],
            ]
          : counters
  const state =
    inventory && r.status === 'PASS'
      ? '已核对声明，未实测'
      : r.status === 'PASS' && reviews.length
        ? '路径通过，输出待复核'
        : { PASS: '本次矩阵通过', FAIL: '验收未通过', RUNNING: '验收进行中' }[r.status]
  const external = r.externalLibSM ?? []
  const extra = external.length ? 'SM' + external.map(esc).join('、SM') + ' 的构建树配置了外部库路径。' : ''
  const summary = [
    mode,
    r.micro ? '算子阶段 ' + ((r.micro.prepareMs + (r.micro.gpuMs ?? 0) + (r.sassMs ?? 0)) / 1000).toFixed(1) + ' 秒' : '',
    r.rows.filter(yes).length + ' / ' + r.rows.length + ' 项通过',
    r.catalog?.rehearsal ? '本地演练包，禁止发布' : '',
    r.devices?.length ? r.devices.length + ' 张 GPU' : '',
    r.compilation?.total ? '编译缓存 ' + r.compilation.hits + ' / ' + r.compilation.total : '',
    r.imageHits ? '复用 ' + r.imageHits + ' 组镜像与规划证据' : '',
    images.some((t) => t.fresh !== undefined)
      ? '构建时效已核对 ' + ratio(images.filter((t) => t.fresh).length, images.length)
      : '',
    r.baseline?.extendedL1 ? '沿用旧基线，新增 L1 独立验收' : '',
    r.prepareMs ? '准备 ' + (r.prepareMs / 1000).toFixed(2) + ' 秒' : '',
    r.gpuMs ? '实卡 ' + (r.gpuMs / 1000).toFixed(2) + ' 秒' : '',
    r.sassMs ? '指令核对 ' + (r.sassMs / 1000).toFixed(2) + ' 秒' : '',
    r.probeMs ? 'CUDA 探针 ' + (r.probeMs / 1000).toFixed(2) + ' 秒' : '',
    r.selection?.omittedModels ? '未执行 ' + r.selection.omittedModels + ' 个压力或路径场景' : '',
    r.catalog ? '签名清单 ' + r.catalog.channel + ' #' + r.catalog.sequence : '',
  ]
    .filter(Boolean)
    .join(' · ')
  return `<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FastLLM · ${windows.length ? 'Windows' : 'NVIDIA'} 验收报告</title>
<style>
:root{color-scheme:light;--line:#dce2e4;--muted:#546574;--ink:#14283a;--green:#006349}
*{box-sizing:border-box}
body{background:#f4f6f8;color:var(--ink);font:14px/1.65 system-ui,"Microsoft YaHei",sans-serif;margin:0;font-variant-numeric:tabular-nums}
main{max-width:1200px;margin:0 auto;padding:32px 30px 50px}
header,section{background:white;border:1px solid var(--line);border-radius:14px;margin-bottom:18px;padding:24px 28px}
header{border:0;background:#102739;color:#fff}
header p{color:#c0d1dd}
header div,footer{display:flex;align-items:center;gap:10px;flex-wrap:wrap;justify-content:space-between}
header b{letter-spacing:1px;color:#8be4ce}
h1,h2,p{margin:0}
h1{font-size:28px;letter-spacing:.2px;line-height:1.45;margin:15px 0 4px}
h2{font-size:19px;margin-bottom:4px}
p,footer,.sub{color:var(--muted);font-size:13px}
.metrics{display:grid;grid-template-columns:repeat(4,1fr);border-top:1px solid #355061;margin-top:22px;padding-top:17px}
.metrics span{font-size:13px;color:#bed0db}
.metrics strong{display:block;font-size:24px;color:#fff}
.tag{display:inline-block;font-size:12px;font-weight:650;padding:3px 10px;background:#edf1f4;color:#465a69;border-radius:6px;white-space:nowrap}
.PASS{background:#def6ed;color:var(--green)}
.proxy{background:#e4effe;color:#214f91}
.cli,.RUNNING{background:#fff1d4;color:#8c4c05}
.FAIL{background:#ffe9e9;color:#9b2929}
.reason{white-space:normal;overflow-wrap:anywhere;padding:6px 0}
.scroll{overflow-x:auto;margin-top:15px}
table{width:100%;border-collapse:collapse;white-space:nowrap;text-align:left;font-size:13px}
td,th{border-bottom:1px solid #e8eced;padding:12px 9px}
th{background:#f3f6f7;font-size:12px;color:#4f6474;font-weight:600}
tr:last-child td{border:0}
td:first-child{font-weight:650}
@media screen and (min-width:600px){.features td:first-child,.features th:first-child{position:sticky;left:0;box-shadow:1px 0 #e8eced}.features td:first-child{background:white}}
td .sub{display:block;font-size:12px;margin-top:2px}
summary{cursor:pointer;padding:7px 0;color:#214f76}
details{border-top:1px solid var(--line)}
pre{font-size:12px;line-height:1.7;white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f7fa;padding:12px;border-radius:7px}
aside{padding:0 5px 16px;color:#465965;font-size:13px}
footer{padding:0 5px}
@media(max-width:700px){main{padding:14px 10px}header,section{padding:17px 15px}h1{font-size:22px}.metrics{grid-template-columns:repeat(2,1fr)}}
@media print{main{padding:0}section{break-inside:avoid}header{print-color-adjust:exact}.scroll{overflow:visible}td,th{padding:5px 3px;font-size:10px}}
</style></head><body><main>
<header><div><b>FASTLLM &nbsp; / &nbsp; ${windows.length ? 'WINDOWS' : 'NVIDIA'}</b>${badge(r.status, state)}</div>
<h1>${r.selection?.mode === 'perf' ? '跨架构算子实测' : windows.length ? 'Windows 安装验收' : '推理引擎验收报告'}</h1><p>${esc(g ? g.name + ' · SM' + g.sm + ' · 驱动 ' + g.driver : '无实卡记录')} · ${windows.length ? '' : 'Runtime '}${esc(r.runtime)} · ${fmt(r.elapsedMs / 1000)} 秒</p>
<div class="metrics">${join(metrics.map(([label, value]) => `<span>${label}<strong>${value}</strong></span>`))}</div></header>
<aside><b>${esc(summary)}</b></aside>
<aside>${g ? '实卡证据仅覆盖 SM' + esc(g.sm) + '。其他架构的性能、精度和显存极限仍需对应硬件确认。' : '本页没有真卡推理证据。'}${extra}${r.baseline ? (r.policy ? '算子延迟增幅及吞吐降幅阈值为 ' : perf.length ? '延迟增幅阈值为 ' : 'Decode 降幅阈值为 ') + esc(r.baseline.limit) + '%。' : '未提供性能基线，本次不判定速度回退。'}</aside>
${errors.length ? section('需处理的异常', '检查失败或证据不全时，验收程序返回非零退出码。', join(errors.map((e) => `<pre>${esc(e)}</pre>`))) : ''}
${stress ? stressView(stress) : ''}
${r.features && r.selection?.mode !== 'stress' ? '<div class="features">' + featureView(r, { section, table, badge, esc }) + '</div>' : ''}
${perf.length ? heatmap(perf, g, { esc, engine, section, table }) : ''}
${numeric ? numericTable(numeric) : ''}
${
  units.length
    ? section(
        '算子与策略 · ' + ratio(units.filter(yes).length, units.length),
        'GPU 项在本机原生架构执行。CPU 项验证调度与内存约束。单卡分片模拟不覆盖多卡通信。耗时包含进程启动。',
        table(
          ['组件', '执行位置', '检查内容', '用时', '结果'],
          units.map((t) => [
            engine(t.engine),
            t.device === 'GPU' ? 'GPU ' + esc(t.gpu ?? '—') + ' · SM' + esc(t.sm ?? '—') : 'CPU',
            esc(t.label),
            t.ms != null ? esc(t.ms) + ' ms' : '—',
            badge(t.status),
          ]),
        ),
      )
    : ''
}
${
  windows.length
    ? section(
        'Windows x64 离线安装',
        '使用中文和空格目录，重复安装须零下载。桌面端仅核对安装文件，图形界面另行验收。',
        table(
          ['组件', '版本', '二次下载', '版本命令', '结果'],
          windows.map((t) => [
            esc(t.engine),
            esc(t.data?.version ?? '—'),
            t.data ? '0 B' : '—',
            t.data?.versionChecked ? '通过' : '未运行',
            badge(t.status),
          ]),
        ),
      )
    : ''
}
${
  paths.length
    ? section(
        '实卡执行计数',
        '按推理窗口统计。未触发表示没有该路径的运行证据，不能据此推断已优化。',
        table(
          [
            '场景',
            '图回放',
            '重捕获',
            'GDN 融合',
            'MoE 命中',
            '分组 IQ3',
            '前缀命中',
            'KV 借 / 还',
            'Muse 候选数 × 轮数',
            '序列',
            '结果',
          ],
          paths.map((t) => {
            const d = t.data?.observed
            return [
              esc(t.name),
              ratio(d?.graph.replays, d?.graph.eligible),
              esc(d?.graph.recapture ?? '—'),
              ratio(d?.gdn?.fused, d?.gdn?.eligible),
              d?.moe?.streamed
                ? '流式 ' + ratio(d.moe.streamed, d.moe.eligible)
                : d?.moe?.eligible
                  ? '分组 ' + ratio(d.moe.grouped, d.moe.eligible)
                  : '未触发',
              ratio(d?.iq3?.grouped, d?.iq3?.eligible),
              ratio(d?.prefix?.cached, d?.prefix?.input),
              d?.kv?.borrow_bytes || d?.kv?.return_bytes
                ? esc(d.kv.borrow_bytes) + ' / ' + esc(d.kv.return_bytes) + ' B'
                : '未触发',
              d?.adaptive
                ? esc(
                    Object.entries(d.adaptive.candidates)
                      .map(([k, n]) => k + '×' + n)
                      .join(' · '),
                  )
                : '—',
              t.data?.golden ? '摘要一致' : t.data?.tokenDigest ? '已采集' : '—',
              badge(t.status),
            ]
          }),
        ),
      )
    : ''
}
${
  upgrades.length
    ? section(
        '离线升级与回滚',
        '独立 Hub 目录。旧版、新版和回滚后均须成功加载模型。',
        table(
          ['组件', '旧版本', '升级后', '回滚后', '结果'],
          upgrades.map((t) => {
            const u = t.data.upgrade
            return [
              engine(t.engine),
              esc(u.previous),
              esc(u.current),
              esc(u.rollback),
              badge(u.healthy ? 'PASS' : 'FAIL'),
            ]
          }),
        ),
      )
    : ''
}
${
  pkg.length
    ? section(
        '签名包验证',
        '核对包与镜像摘要，在独立目录装配依赖并执行引擎描述命令。系统仍可提供动态库，具体名称见证据。',
        matrix(pkg, 'engine', engine, (t) =>
          badge('PASS', t.data.requires.length ? '共享库 ' + t.data.requires.length : '已验证'),
        ),
      )
    : ''
}
${
  pressure.length
    ? section(
        '实卡显存压力与生成',
        '预留量按实际剩余显存校验。单请求、4K 上下文、关闭推测。首轮输入速率包含首 token 等待，热请求 TTFT 和 Decode 取后三轮中位数。',
        table(
          [
            '引擎',
            '剩余 / 预算',
            '方案',
            '加载',
            '首轮输入 tok/s',
            '热 TTFT',
            'Decode tok/s',
            '较基线',
            '检查',
          ],
          pressure.map((t) => {
            const d = t.data
            return [
              engine(t.engine),
              fmt(t.freeMiB / 1024) + ' GiB / ' + (d ? esc(d.budgetMiB) + ' MiB' : '—'),
              d ? modes[d.mode] + (d.placement ? ' · ' + esc(d.placement.device) : '') : '—',
              d?.loadMs ? fmt(d.loadMs / 1000) + ' s' : '—',
              fmt(d?.firstPromptRate),
              d?.ttft ? fmt(d.ttft) + ' ms' : '—',
              fmt(d?.decode),
              t.delta == null ? '—' : 'Decode ' + fmt(t.delta) + '%' +
                (t.prefillDelta == null ? '' : ' · 输入 ' + fmt(t.prefillDelta) + '%'),
              badge(t.status, yes(t) ? (t.kind === 'bench' ? '4 轮 + 答案' : '仅规划') : t.status),
            ]
          }),
        ) +
          `<p>${r.released ? '显存占用已释放。' : '尚未完成释放确认。'}固定答案检查为 19 + 23 = 42，完整精度评测另行执行。</p>`,
      )
    : ''
}
${
  images.length
    ? section(
        '目标架构镜像与启动规划',
        '检查目标 cubin、关键算子符号和引擎接口。规划用例在禁用 GPU 时执行，包含预期拒绝。CLI 表示该架构仅提供命令行路径。',
        matrix(images, 'engine', engine, (t) => {
          const d = t.data
          return (
            badge(d.cli ? 'cli' : 'PASS', d.cli ? 'CLI · ' + d.profile : d.profile) +
            `<span class="sub">${d.kernels.length} 组符号 · ${Object.keys(d.plans).length} 规划${d.reused ? ' · 复用' : ''}</span>`
          )
        }),
      )
    : ''
}
${
  probes.length
    ? section(
        'CUDA 执行分支',
        '蓝色表示以目标 compute 编译后在当前 GPU 上运行。绿色表示实卡原生运行。不同 compute 可能复用同一实现，执行次数不等于独立优化数。',
        matrix(
          probes,
          'name',
          (id) =>
            ({
              router: '专家路由 · 32 例',
              topk: 'Top-K · 双流图回放',
              lru: 'LRU · KV 借还',
              branches: 'FastQ4 · GDN / E2M1 / 混推路由',
            })[id] ?? esc(id),
          (t) => (t.sm === g?.sm ? badge('PASS', '原生') : badge('proxy', '模拟')),
        ),
      )
    : ''
}
${section('验收证据', '展开查看算子名称、规划断言、编译目标和每轮原始读数。', join(r.rows.filter((t) => t.data).map((t) => details(esc(rowLabel(t)), JSON.stringify(t.data, null, 2)))) + details('执行环境和配置指纹', JSON.stringify({ selection: r.selection, devices: r.devices, prepareMs: r.prepareMs, gpuMs: r.gpuMs, probeMs: r.probeMs, compilation: r.compilation, catalog: r.catalog, gpu: g, toolkits: r.toolkits, matrix: r.matrix, hub: r.hub, externalLibSM: external, baseline: r.baseline }, null, 2)))}
<footer><span>${esc(r.started)} · UTC</span><span>${esc(r.schema)}</span></footer>
</main></body></html>`
}
