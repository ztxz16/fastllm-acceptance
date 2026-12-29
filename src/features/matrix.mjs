const labels = {
  identity: '权重核对',
  auto: '自动配置',
  start: '真实启动',
  penalties: '采样惩罚',
  offlinePenalties: '离线惩罚',
  chat: '短答',
  stream: '流式多轮',
  tools: '工具闭环',
  prefix: '前缀复用',
  parallel: '双并发',
  cancel: '取消补位',
  metrics: '指标',
  stop: '停止回收',
  vision: '识图',
  tp: 'TP',
  pp: 'PP',
  graph: '整图',
  tier: '分层 KV',
  loan: '显存借还',
  draft: '动态推测',
  hybrid: '混推',
  exchange: '专家交换',
  strict: '零分配',
  long: '长上下文',
}

// Keep support, scope and measurements separate. A successful image is not generation proof.
export function capabilities(m) {
  const known = Boolean(m.declared)
  const support = {}
  for (const key of Object.keys(labels)) {
    let state = known && m.required.includes(key) ? 'supported' : 'unknown'
    if (known && key === 'offlinePenalties' && m.engine === 'fastdsv41') state = 'native_only'
    if (known && ['tp', 'pp', 'hybrid', 'tier', 'draft', 'long'].includes(key)) state = 'conditional'
    if (known && ['fastq4', 'fastdsv41', 'fasthy4flash'].includes(m.engine) && key === 'exchange')
      state = 'conditional'
    if (known && key === 'graph') state = 'conditional'
    if (known && ['fastq4', 'fastnano', 'fastdsv41'].includes(m.engine) && key === 'loan')
      state = 'conditional'
    if (m.engine === 'fastq4' && key === 'strict') state = 'conditional'
    if (key === 'identity') state = 'required'
    if (key === 'tools' || key === 'prefix' || key === 'parallel') state = known ? 'conditional' : 'unknown'
    if (key === 'vision' && known) state = m.required.includes(key) ? 'conditional' : 'native_only'
    if (m.engine === 'fastmuse') {
      if (['hybrid', 'tier', 'exchange', 'loan', 'pp'].includes(key)) state = 'unsupported'
      if (key === 'tp') state = 'native_only'
    }
    support[key] = state
  }
  return support
}

export function summarize(view, rows) {
  const byModel = rows.filter((r) => r.kind === 'feature')
  const matrix = []
  for (const m of view.models) {
    const test = byModel.find((t) => t.name === m.id)
    const sms = new Set([...(m.sm ?? []), ...m.targets])
    for (const t of rows) if (t.kind === 'advanced' && t.model === m.id && t.sm) sms.add(t.sm)
    if (test?.sm) sms.add(test.sm)
    if (!sms.size) sms.add(null)
    for (const sm of sms) {
      const active = test && test.sm === sm ? test : null
      const advanced = rows.filter((t) => t.kind === 'advanced' && t.model === m.id && t.sm === sm)
      const image = rows.find((r) => r.kind === 'image' && r.engine === m.engine && r.sm === sm)
      const load = rows.find((r) => r.kind === 'stress' && r.model === m.id && r.sm === sm)
      const hybrid = rows.find((r) => r.kind === 'bench' && r.engine === m.id && r.sm === sm &&
          r.expect === 'hybrid' && (r.status === 'FAIL' || r.data?.placement))
      const cli = m.primary != null && m.primary !== sm
      const supported = m.sm?.includes(sm)
      const measured = active?.data?.checks
      const stale =
        (load?.data?.identity && load.data.identity.revision !== m.revision) ||
        (measured?.identity?.revision && measured.identity.revision !== m.revision) ||
        advanced.some((t) => t.data?.identity && t.data.identity.revision !== m.revision)
      const status = stale ? 'STALE' : (active?.status ?? 'UNTESTED')
      const checks = {}
      for (const [key, support] of Object.entries(m.support ?? capabilities(m))) {
        const probe = advanced.find((t) => t.rules.includes(key))
        const state = probe
          ? (probe.data?.checks?.[key]?.status ?? (probe.status === 'PASS' ? 'UNTESTED' : probe.status))
          : measured?.[key]?.status
        let result = state ?? 'UNTESTED'
        const longLoad = load?.data?.longLoad ?? load?.data?.combinedLoad
        if (key === 'long' && longLoad)
          result = longLoad.validated || (load.status === 'PASS' && load.data.long?.length === 2)
            ? 'PASS' : load.status === 'FAIL' ? 'FAIL' : 'UNTESTED'
        if (key === 'hybrid' && hybrid) result = hybrid.status
        if (stale) result = 'STALE'
        else if (status === 'BLOCKED' && m.required.includes(key) && state !== 'PASS') result = 'BLOCKED'
        else if (!state && (cli || supported === false || ['unsupported', 'native_only'].includes(support)))
          result = 'NA'
        checks[key] = result
      }
      const plan = active?.data?.loads?.find((l) => l.profile === 'auto')?.plan
      const observed = active?.data?.loads?.map((l) => ({
        profile: l.profile,
        method: l.metrics?.speculative?.method,
        proposed: l.metrics?.speculative?.proposed,
        accepted: l.metrics?.speculative?.accepted,
        batchReplays: l.metrics?.graph?.batch_replays,
        prefillRows: l.metrics?.graph?.prefill_rows,
      }))
      matrix.push({
        id: m.id,
        sm,
        scope: cli ? 'cli' : supported ? 'hub' : 'unknown',
        profile: m.profiles?.[sm],
        advanced: advanced.length
          ? Object.fromEntries(advanced.map((t) => [t.name, stale ? 'STALE' : t.status]))
          : undefined,
        evidence: stale
          ? 'stale'
          : load?.status === 'PASS' || active?.data?.checks?.start?.status === 'PASS' || advanced.some((t) => t.status === 'PASS')
            ? 'physical'
            : image?.status === 'PASS'
              ? image.simulate
                ? 'planner'
                : 'image'
              : 'declaration',
        placement: plan?.mode,
        observed,
        image: image?.status ?? 'UNTESTED',
        status,
        checks,
      })
    }
  }
  return matrix
}

const statuses = {
  PASS: '通过',
  FAIL: '失败',
  UNTESTED: '未测',
  PENDING: '等待',
  BLOCKED: '阻塞',
  STALE: '已过期',
  NA: '不适用',
}
const supportLabels = {
  supported: '支持',
  required: '必查',
  conditional: '有条件',
  native_only: '仅原生',
  unsupported: '不支持',
  unknown: '未知',
}
export function featureView(r, { section, table, badge, esc }) {
  const v = r.features
  if (!v) return ''
  const rows = r.rows.filter((t) => t.kind === 'feature')
  const matrix = v.matrix ?? summarize(v, r.rows)
  const tag = (s) => badge(s === 'BLOCKED' || s === 'STALE' ? 'cli' : s, statuses[s] ?? s)
  const sub = (s) => '<span class="sub">' + esc(s) + '</span>'
  const keys = Object.keys(labels)
  const primary = keys.filter((k) => v.models.some((m) => m.required.includes(k)))
  const model = (m) =>
    esc(m.name) +
    sub(m.id + (m.name.includes(m.quant) ? '' : ' · ' + m.quant) + ' · ' + m.revision.slice(0, 9))
  const lookup = (m) => rows.find((x) => x.name === m.id)
  const advanced = r.rows.filter((t) => t.kind === 'advanced')
  const advancedRows = matrix
    .filter((x) => x.advanced)
    .map((x) => {
      const m = v.models.find((m) => m.id === x.id)
      const pick = (name) => advanced.find((t) => t.name === name && t.model === x.id && t.sm === x.sm)
      const verify = pick('verify'),
        tp = pick('tp2')
      const d = verify?.data
      const stale = x.evidence === 'stale'
      const status = (k) => ([verify, tp].some((t) => t?.rules.includes(k)) ? tag(x.checks[k]) : sub('—'))
      const checks = { ...d?.checks, ...tp?.data?.checks }
      const ranks = checks.tp?.rankMiB
      const graph = (g) =>
        g && !stale
          ? g.replays +
            ' / ' +
            g.eligible +
            (g.eligible ? ' · ' + ((100 * g.replays) / g.eligible).toFixed(1) + '%' : '') +
            (g.anchor
              ? ' · 另有单行 ' + g.anchor.replays + '/' + (g.anchor.replays + g.anchor.unreplayed)
              : '') +
            (g.recapture ? ' · 重捕获 ' + g.recapture : '')
          : '—'
      const bins = (h) =>
        Object.entries(h ?? {})
          .map(([k, n]) => k + '×' + n)
          .join(' · ')
      const loan = checks.loan,
        swap = checks.exchange,
        c = d?.comparison
      const unit = c?.unit === 'token' ? 'token' : '字符'
      const control = d?.control
      const repeats = !control
        ? ''
        : control.equal
          ? sub('普通解码 ' + control.digests.length + ' 次一致')
          : badge('cli', '普通解码需复核') +
            sub('第 ' + control.firstDifference + ' 个 token · ID ' + control.ids.join(' / '))
      return [
        model(m) +
          sub('SM' + x.sm + (tp?.data?.devices?.length === 2 ? ' · GPU ' + tp.data.devices.join(' + ') : '')),
        status('tp') +
          (ranks && !stale
            ? sub(ranks.join(' / ') + ' MiB') +
              (checks.tp.smPercent ? sub('SM ' + checks.tp.smPercent.join('% / ') + '%') : '')
            : ''),
        status('graph') +
          (d?.auto ? sub('动态 ' + graph(d.auto.graph)) + sub('固定 ' + graph(d.fixed?.graph)) : ''),
        status('draft') +
          (d?.auto && !stale
            ? sub('动态 ' + bins(checks.draft?.histogram ?? d.auto.histogram)) +
              sub('固定 ' + bins(d.fixed?.histogram)) +
              sub('接受 ' + d.auto.accepted + ' / ' + d.auto.proposed)
            : ''),
        status('loan') +
          (loan?.borrowBytes && !stale
            ? sub('借 ' + loan.borrowBytes / 1048576 + ' MiB') +
              sub('还 ' + loan.returnBytes / 1048576 + ' MiB')
            : ''),
        status('exchange') + (swap?.replacements && !stale ? sub('替换 ' + swap.replacements + ' 次') : ''),
        stale
          ? tag('STALE')
          : !c
            ? sub('未比较')
            : (c.equal
                ? tag('PASS') + sub(c.commonPrefix + ' ' + unit + ' 一致')
                : badge('cli', '需复核') +
                  sub('首次分歧 · 第 ' + c.firstDifference + (c.unit === 'token' ? ' 个 token' : ' 个字符')) +
                  (c.ids ? sub('动态 / 固定 ID ' + c.ids.join(' / ')) : '')) + repeats,
      ]
    })
  const here = (m) => matrix.find((x) => x.id === m.id && x.sm === (lookup(m)?.sm ?? null))
  const outcomes = v.models.map((m) => {
    const t = lookup(m),
      s = here(m)
    const loads = t?.data?.loads ?? []
    const steps = m.required.map((k) => s?.checks[k])
    const details = t?.data?.checks
    const duration =
      t?.ms != null && loads.length
        ? sub('SM' + t.sm + ' · GPU ' + t.gpu + ' · ' + (t.ms / 1000).toFixed(1) + 's')
        : ''
    const cell = (k) => {
      if (!m.required.includes(k)) return sub('—')
      const status = s?.checks[k] ?? t?.status ?? 'UNTESTED'
      let note = ''
      if (status === 'PASS' && k === 'prefix' && details?.prefix?.input)
        note = sub(details.prefix.cached + ' / ' + details.prefix.input)
      if (status === 'PASS' && k === 'parallel' && details?.parallel?.peak)
        note = sub('峰值 ' + details.parallel.peak)
      return tag(status) + note
    }
    return [
      model(m) + duration,
      tag(s?.status ?? t?.status ?? 'UNTESTED') +
        sub(steps.filter((a) => a === 'PASS').length + ' / ' + steps.length),
      ...primary.map(cell),
      esc(
        loads
          .map((l) => l.profile + ' ' + (l.loadMs ? (l.loadMs / 1000).toFixed(1) + 's' : '—'))
          .join(' · ') || '—',
      ),
    ]
  })
  const errors = v.models
    .flatMap((m) => {
      const t = lookup(m),
        reasons = Object.entries(t?.data?.checks ?? {}).filter(([, x]) => x.error)
      if (!reasons.length && (t?.error || m.blocked)) reasons.push(['', { error: t?.error ?? m.blocked }])
      return reasons.map(
        ([k, x]) =>
          '<p class="reason"><b>' +
          esc(m.id + ' · ' + (labels[k] ?? '环境')) +
          '</b>　' +
          esc(x.error) +
          '</p>',
      )
    })
    .join('')
  const sms = [...new Set(matrix.map((x) => x.sm).filter(Boolean))].sort((a, b) => a - b)
  const smTable = table(
    ['模型与权重', ...sms.map((sm) => 'SM' + sm)],
    v.models.map((m) => [
      model(m),
      ...sms.map((sm) => {
        const x = matrix.find((x) => x.id === m.id && x.sm === sm)
        if (!x) return sub('未声明')
        return (
          (x.scope === 'cli' ? badge('proxy', '仅 CLI') : tag(x.status)) +
          sub((x.profile ?? '未知') + ' · 镜像' + statuses[x.image]) +
          (x.advanced
            ? sub(
                Object.entries(x.advanced)
                  .map(([k, s]) => (k === 'verify' ? '验证' : 'TP2') + statuses[s])
                  .join(' · '),
              )
            : '')
        )
      }),
    ]),
  )
  const limits = table(
    ['模型', '工具', '视觉输入', '多卡', 'KV', '推测策略', 'Windows'],
    v.models.map((m) => [
      esc(m.id),
      ...['tool', 'media', 'parallel', 'tier', 'draft'].map((k) => esc(m.limits?.[k] ?? '未知')),
      esc(m.windows ?? '未知'),
    ]),
  )
  const caps = table(
    ['模型', ...keys.map((k) => labels[k])],
    v.models.map((m) => [
      esc(m.id),
      ...keys.map((k) => esc(supportLabels[(m.support ?? capabilities(m))[k]])),
    ]),
  )
  const plans = rows.flatMap((t) =>
    (t.data?.loads ?? []).map(({ profile, plan: p, metrics, stopped, released }) => [
      esc(t.name),
      esc(profile),
      esc(p?.mode ?? '—'),
      esc(p?.memory ?? '—'),
      esc(p?.precision ?? '—'),
      esc(p?.kv ?? '—'),
      esc(p?.context ?? '—'),
      esc(p?.concurrency ?? '—'),
      esc(p?.speculative ?? '—') + (p?.threshold ? sub('阈值 ' + p.threshold) : ''),
      esc(metrics?.speculative?.method ?? '—'),
      esc(metrics?.speculative?.proposed ?? '—'),
      esc(metrics?.speculative?.accepted ?? '—'),
      esc(metrics?.graph?.batch_replays ?? '—'),
      esc(metrics?.batch?.last_decode ?? '—'),
      stopped && released ? tag('PASS') : sub('未确认'),
    ]),
  )
  return (
    (advancedRows.length
      ? section(
          'P2 高级功能验收 · 实卡路径',
          'TP2 显示同一进程在两卡的显存与采样期内 SM 利用率。整图只统计单卡推测验证轮次。选宽按候选数 × 轮数列出，不含锚点。借还记录 KV 容量变化。横线表示本场景未覆盖。动态与固定输出分歧需复核，阻止发版。',
          table(
            ['模型与权重', '双卡 TP', '验证整图回放', '动态选宽', 'KV 显存借还', '专家交换', '贪心输出对照'],
            advancedRows,
          ),
        )
      : '') +
    (r.selection?.mode === 'advanced'
      ? ''
      : section(
          '上架模型功能验收',
          '按模型 ID 和目录版本逐项核对。只统计本次真实运行，未测与环境阻塞均不能放行。横线表示没有该项 Hub 必测要求。',
          table(['模型与权重', '本轮', ...primary.map((k) => labels[k]), '各次加载'], outcomes) + errors,
        )) +
    section(
      '架构覆盖',
      '每格上方为 Hub 功能结果，下方为引擎构建档、镜像证据和本次 P2 路径结果。兼容目标与模拟分支不能代替实卡。',
      smTable,
    ) +
    (plans.length
      ? section(
          '实际启动与执行观察',
          '计划参数与引擎计数分别展示。末次解码批量只代表最后一次采样，双并发按 Hub 请求重叠与输出隔离判定。回放和草稿数量不能证明整图命中率或动态选宽。',
          table(
            [
              '模型',
              '场景',
              '放置',
              '内存模式',
              '计划精度',
              'KV',
              '上下文',
              '并发',
              '计划推测',
              '引擎上报',
              '提议',
              '接受',
              '批量回放',
              '末次解码批量',
              '回收',
            ],
            plans,
          ),
        )
      : '') +
    section(
      '功能声明与限制',
      'Hub 受管模型和原生 CLI 分开记录。声明来自引擎清单和验收规则，不替代真机结果。未知表示缺少统一承诺。',
      caps +
        limits +
        '<details><summary>原生变体与引擎声明</summary><pre>' +
        esc(
          JSON.stringify(
            v.models.map((m) => ({ id: m.id, models: m.native, features: m.declared })),
            null,
            2,
          ),
        ) +
        '</pre></details>',
    ) +
    section(
      '草稿与媒体目录',
      '草稿需与主模型配对，媒体生成使用独立验收。此处仅列目录，未执行生成的项目不计通过。',
      table(
        ['组件', '目录声明', '本轮'],
        [
          ...v.drafts.map((d) => [esc(d.id), esc(d.name) + sub(d.revision.slice(0, 9)), tag('UNTESTED')]),
          ...v.plugins.map((p) => [esc(p.engine), esc(p.capabilities.join(' · ')), tag('UNTESTED')]),
        ],
      ),
    )
  )
}
