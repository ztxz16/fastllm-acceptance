// All report values are escaped. The browser only clones inert markup.
export function heatmap(rows, gpu, { esc, engine, section, table }) {
  const sms = [...new Set(rows.map((t) => t.sm))].sort((a, b) => a - b)
  const cells = rows.flatMap((t) => t.data?.cases ?? [])
  const native = new Map(
    rows
      .filter((t) => t.sm === gpu?.sm)
      .flatMap((t) => (t.data?.cases ?? []).map((c) => [t.engine + '/' + c.id, c])),
  )
  const excess = (t, c) =>
    Math.max(0, c.launches - (native.get(t.engine + '/' + c.id)?.launches ?? c.launches))
  const count = cells.reduce((n, c) => n + (c.rounding?.length ?? 0), 0)
  const legends = ['路径不符', '库回退', '部分融合', '目标融合', '融合及指令核对']
  const delta = (c) =>
    Number.isFinite(c.change)
      ? (Math.abs(c.change) < 0.05 ? '0.0' : (c.change > 0 ? '+' : '') + c.change.toFixed(1)) + '%'
      : ''
  const micros = (v) => (Number.isFinite(v) ? v.toFixed(2) + ' μs' : '—')
  const tags = legends.map((text, i) => `<span class="tag f${i}">F${i} · ${text}</span>`).join(' ')
  const hint =
    '每格显示单次耗时中位数、融合等级和 Kernel 执行次数（K）。橙色边线标出比同输入原生分支多用 Kernel 的场景。百分比表示相对基线的延迟变化，越低越好。点选查看实际路径。'
  const select = `<div class="legend">${tags}</div>
 <p>按算子和输入形状分别分级。F4 核对图内函数的静态 SASS，不能推断实际指令执行次数。模拟列全部运行在 SM${esc(gpu?.sm ?? '—')} 上。</p>
 ${count ? `<p>FastDSV41 有 ${count} 个 BF16 结果与顺序累加相差一个相邻表示值，已用独立的归约或中点舍入参考复核。</p>` : ''}
 <div class="filters"><label>显示 <select id="scope"><option value="all">全部场景</option><option value="split">含回退或部分融合</option><option value="extra">比原生多用 Kernel</option><option value="error">异常或缺少数据</option></select></label>
 <span id="result" aria-live="polite"></span></div>`
  function cell(t, c) {
    if (!t) return '<span class="sub">未列入</span>'
    if (!c) return '<span class="tag FAIL missing">未测得</span>'
    const failed = c.issues.length || c.level < c.expected
    const extra = excess(t, c)
    const grade = esc(c.level)
    const info = [
      '每组 ' + c.iters + ' 次 × ' + c.samples.length + ' 组 · 每次回放 ' + c.replays + ' 次',
      '中位数 ' + micros(c.us) + ' · P90 ' + micros(c.p90) + ' · 相对 MAD ' + (100 * c.mad).toFixed(2) + '%',
      extra && '相同输入比原生分支多执行 ' + extra + ' 个 Kernel',
      c.baseUs && '基线 ' + micros(c.baseUs) + ' · 延迟变化 ' + delta(c),
      '每次执行 ' +
        c.launches +
        ' 个 Kernel · 拷贝 ' +
        c.copies * c.replays +
        ' 次 · 清零 ' +
        c.clears * c.replays +
        ' 次',
      c.instructions &&
        '静态指令 · ' +
          c.asmKernel +
          ' · ' +
          Object.entries(c.instructions)
            .map(([op, n]) => op + ' × ' + n)
            .join(' / '),
      c.rounding?.length && 'BF16 相邻值复核 ' + c.rounding.length + ' 项',
      '原始读数 (μs)  ' + c.samples.join('  '),
      ...c.issues,
    ]
      .filter(Boolean)
      .join('\n')
    return `<button class="heat f${grade}${extra ? ' extra' : ''}${failed ? ' bad' : ''}" title="${esc(c.path)} · P90 ${micros(c.p90)}">
    <strong>${micros(c.us)}</strong> <small>F${grade} · ${esc(c.launches)} K${delta(c) ? ' · ' + delta(c) : ''}</small>
    </button><template><h2 id="case-title">${engine(t.engine)} · SM${esc(t.sm)} · ${esc(c.label)}</h2>
    <p>${esc(c.path)} · F${grade} / 要求 F${esc(c.expected)} · ${esc(t.toolkit)}</p>
    <pre>${esc(info)}</pre><b>图中 Kernel · 单次回放</b>
    ${c.kernels.map((k) => `<pre>${esc(k.library ? '库函数' : '引擎')} · compute_${esc(k.ptx)} → sm_${esc(k.cubin)}\n${esc(k.symbol)}</pre>`).join('')}</template>`
  }
  const groups = [...new Set(rows.map((t) => t.engine))].map((id) => {
    const subset = rows.filter((t) => t.engine === id)
    const labels = new Map(subset.flatMap((t) => (t.data?.cases ?? []).map((c) => [c.id, c.label])))
    const headers = ['算子与输入', ...sms.map((sm) => 'SM' + sm + (sm === gpu?.sm ? ' 原生' : ' 模拟'))]
    const data = [...labels].map(([key, label]) => [
      esc(label),
      ...sms.map((sm) => {
        const t = subset.find((t) => t.sm === sm)
        return cell(
          t,
          t?.data?.cases?.find((c) => c.id === key),
        )
      }),
    ])
    const note =
      {
        fastq4:
          '双层递归使用合成输入共享工作区。预填充 64 行按 8 行一组回放，解码和验证分别执行 1 行与 4 行。',
        fastnano: '4K 稀疏注意力和 Top-10 分组专家独立计时。点选对比数据打包与索引操作。',
        fastmuse: '固定 256 维输入和 128 列输出，使用量化投影的结果摘要复核。未测量完整 DFlash2 回合。',
        fastdsv41: '直接调用分组专家算子，验证 SIMT 与 MMA 路径。模型格式能否通过 Hub 启动，需另行核对。',
      }[id] ?? ''
    return section(
      engine(id),
      note,
      '<div class="grid">' + (data.length ? table(headers, data) : '<p>暂无测量数据</p>') + '</div>',
    )
  })
  return `<style>
 .legend{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:10px}
 .filters{display:flex;align-items:center;gap:12px;margin-top:14px}
 select,dialog button{border:1px solid #c3d0d6;border-radius:6px;padding:5px 8px;color:inherit;background:white;cursor:pointer}
 .grid td,.grid th{text-align:center;padding:4px;border:none}
 .grid th{padding:8px 4px}
 .grid td:first-child,.grid th:first-child{text-align:left;padding-right:12px;position:sticky;left:0;background:#fff;white-space:normal;min-width:112px}
 .heat{width:100%;min-width:112px;cursor:pointer;border:0;padding:6px 5px;border-radius:6px;color:inherit;font:inherit}
 .heat:hover,.heat:focus-visible{outline:2px solid #243751}
 .heat.extra{box-shadow:inset 4px 0 #d47816}
 .heat small{display:block;line-height:1.3}
 .f1{color:#814400;background:#ffebc7}.f2{color:#214f81;background:#dfedff}.f3{color:#055849;background:#bdeedf}
 .f4{color:#fff;background:#006959}.f0,.bad{color:#92252b;background:#ffe0df}
 dialog{border:0;border-radius:12px;width:min(780px,95vw);color:inherit;padding:24px}
 dialog button{float:right}dialog::backdrop{background:#10273980}
 @media print{.grid td,.grid th{padding:2px}.heat{min-width:0;print-color-adjust:exact}.filters{display:none}}
 </style>${section('融合与延迟', hint, select)}${groups.join('')}
 <dialog aria-labelledby="case-title" id="evidence"><form method="dialog"><button>关闭</button></form><div></div></dialog>
 <script>
 const evidence=document.querySelector('#evidence')
 document.addEventListener('click',event=>{
  const button=event.target.closest('.heat')
  if(!button)return
  evidence.querySelector('div').replaceChildren(button.nextElementSibling.content.cloneNode(true))
  evidence.showModal()
 })
 const scope=document.querySelector('#scope')
 function filter(){
   let shown=0
   for(const grid of document.querySelectorAll('.grid')){
    let count=0
    for(const tr of grid.querySelectorAll('tbody tr')){
      tr.hidden=scope.value!=='all'&&!tr.querySelector(scope.value==='split'?'.f1,.f2':scope.value==='extra'?'.extra':'.bad,.missing')
      if(!tr.hidden)count++
    }
    grid.closest('section').hidden=!count&&grid.querySelector('table')!==null
    shown+=count
   }
   document.querySelector('#result').textContent=shown+' 组输入'
 }
 scope.addEventListener('change',filter)
 filter()
 </script>`
}
