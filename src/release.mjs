import { check } from './process.mjs'
import { unitRows } from './l1/suite.mjs'
import { probes } from './gpu.mjs'
import { checkStress } from './features/stress.mjs'
import { suites } from './perf/cases.mjs'
import { checkCoverage, core } from './features/catalog.mjs'
import { checkAdvanced } from './advanced/run.mjs'

// A machine-local JSON file may add tests or change file locations, never remove this floor.
export const policy = 'nvidia-hub-v1'
export function validateReference(cfg, r) {
  check(r?.schema === 'fastllm.acceptance.v1' && r.policy === policy &&
    ['baseline', 'release'].includes(r.selection?.mode) && r.status === 'PASS' &&
    r.released === true && r.errors?.length === 0 && r.rows.every(t => t.status === 'PASS') &&
    r.catalog?.sha256 && r.features?.catalog && r.gpu?.sm, 'incomplete or incompatible release reference')
  requireCatalog(r.features)
  checkCoverage(r.features, r.rows)
  checkAdvanced(r.features.models, r.rows, r.gpu.sm)
  checkReleaseEvidence(cfg, r)
}

// Perf and the full suite use different row types. Keep the raw samples in one report.
export function microView(report) {
  return { ...report, selection: { mode: 'perf' }, rows: report.rows.filter(r => r.kind === 'perf') }
}
const sms = [75, 80, 86, 89, 120]
const targets = { fastq4: sms, fastnano: sms, fastmuse: sms, fastdsv41: sms, fasthy4flash: [120] }
const models = {
  fastq4: 'NVFP4',
  'fastq4-fp8': 'FP8',
  fastmuse: 'FP8 Block',
  fastnano: 'MXFP4 / FP8',
  fastdsv41: 'FP4 / FP8',
  fasthy4flash: 'INT4',
}
const paths = [
  ['fastnano', 'nano-streaming', ['replay', 'streamed']],
  ['fastq4', 'gguf-mtp', ['gdn', 'replay', 'strict', 'moe']],
  ['fastq4', 'nvfp4-mtp', ['gdn', 'replay', 'strict', 'prefix']],
  ['fastq4', 'fp8-mtp', ['gdn', 'replay', 'strict']],
  ['fastmuse', 'fp8-dflash2', ['replay']],
]
const pressure = [
  ['fastq4', 16384, 'bench', 'hybrid'],
  ['fastmuse', 16384, 'plan', 'shortage'],
  ['fastmuse', 40960, 'bench', 'gpu'],
]
export function requireReleaseMatrix(cfg) {
  for (const [id, required] of Object.entries(targets)) {
    const e = cfg.engines.find(e => e.id === id)
    check(e?.model && required.every(sm => e.targets.includes(sm) && cfg.compute.includes(sm)),
      'missing release target or compute probe: ' + id)
  }
  const q = cfg.engines.find(e => e.id === 'fastq4')
  const muse = cfg.engines.find(e => e.id === 'fastmuse')
  check(q.fp8 && q.fp8 !== q.model && muse.draft, 'missing distinct Q4 or Muse weights')
  for (const [id, name, rules] of paths) {
    const p = cfg.paths.find(x => x.id === id && x.name === name)
    check(p && rules.every(k => p.rules.includes(k)), 'missing mandatory path or rule: ' + name)
    const e = cfg.engines.find(x => x.id === id)
    if (name === 'gguf-mtp') {
      check(p.model.endsWith('.gguf') && p.mtpFile && p.tokenizer && !p.draft && !p.precision,
        'missing GGUF MTP weights or incompatible precision')
    } else {
      check(p.model === (name === 'fp8-mtp' ? q.fp8 : e.model) &&
        (id === 'fastmuse' ? p.draft === muse.draft : !p.draft) &&
        (name === 'fp8-mtp' ? p.precision === 'fp8' : !p.precision), 'wrong workload: ' + name)
    }
  }
  for (const [id, free, action, expect] of pressure)
    check(cfg.pressure.some(p => p.id === id && p.freeMiB === free && p.action === action && p.expect === expect),
      'missing pressure case: ' + id + ' ' + free)
}

export function requireCatalog(view) {
  for (const [id, quant] of Object.entries(models))
    check(view.models.some(m => m.id === id && m.engine === (id === 'fastq4-fp8' ? 'fastq4' : id) && m.quant === quant),
      'missing mandatory Hub model: ' + id + ' ' + quant)
  for (const m of view.models) {
    check(!m.blocked, m.id + ' ' + m.blocked)
    check(core.every(k => m.required?.includes(k)) &&
      (m.id !== 'fasthy4flash' || m.required.includes('vision')), 'missing model checks: ' + m.id)
  }
}

function evidence(rows, kind, fields) {
  const hits = rows.filter(r => r.kind === kind && Object.entries(fields).every(([k, v]) => r[k] === v))
  check(hits.length === 1 && hits[0].status === 'PASS', 'missing or duplicate ' + kind + ' ' + JSON.stringify(fields))
  return hits[0]
}

export function checkPerfMatrix(cfg, rows) {
  for (const e of cfg.engines) for (const sm of e.targets) {
    const row = evidence(rows, 'perf', { engine: e.id, sm })
    const cases = row.data?.cases
    const required = suites(e.id)
    check(required.length && cases?.length === required.length && required.every(s =>
      cases.some(c => c.id === s.id && !c.issues.length && c.level >= c.expected && c.us > 0)),
    'missing timing or fusion evidence: ' + e.id + ' sm' + sm)
  }
}

export function checkReleaseEvidence(cfg, report) {
  const { rows } = report
  checkPerfMatrix(cfg, rows)
  for (const e of cfg.engines) for (const sm of e.targets) {
    const image = evidence(rows, 'image', { engine: e.id, sm })
    const cli = image.data.cli
    check(cli === false || (cli === true && e.id === 'fastdsv41' && sm < 120),
      'unexpected image coverage: ' + e.id + ' sm' + sm)
    if (cli === false) {
      const pkg = evidence(rows, 'package', { engine: e.id, sm })
      check(pkg.data?.exe && pkg.data.exe === image.data.exe, 'package and image differ: ' + e.id + ' sm' + sm)
    }
    if (e.id === 'fastq4') evidence(rows, 'probe', { sm, name: 'branches', engine: e.id })
  }
  for (const sm of cfg.compute)
    for (const name of Object.keys(probes)) evidence(rows, 'probe', { sm, name })
  unitRows(cfg, (kind, { engine, name }) => evidence(rows, kind, { engine, name }))
  for (const p of cfg.paths) {
    const row = evidence(rows, 'paths', { engine: p.id, name: p.name })
    check(p.rules.every(k => row.data?.rules.includes(k)), 'missing path evidence ' + p.name)
  }
  for (const p of cfg.pressure) {
    const { data } = evidence(rows, p.action, { engine: p.id, freeMiB: p.freeMiB, expect: p.expect })
    check(data?.mode === p.expect, 'pressure expectation not met')
    if (p.action === 'bench') {
      check(data.answer === '42' && data.firstPromptRate > 0 && data.decode > 0, 'missing benchmark')
      if (p.id === 'fastq4' && p.expect === 'hybrid') {
        const observed = data.placement
        check(['mapped-host', 'hybrid'].includes(observed?.device) && observed.expertsMiB > 0 &&
          observed.targetMiB > 0 && observed.targetMiB <= data.budgetMiB &&
          data.budgetMiB <= p.freeMiB, 'missing hybrid evidence')
      }
    }
  }
  const upgrade = rows.find(t => t.kind === 'bench' && t.engine === cfg.packages.upgrade && t.data?.upgrade)?.data.upgrade
  check(upgrade?.healthy && upgrade.previous && upgrade.current && upgrade.rollback === upgrade.previous,
    'missing upgrade and rollback')
  const load = evidence(rows, 'stress', { engine: 'fastq4', model: 'fastq4', sm: report.gpu.sm })
  checkStress(load.data)
  check(load.data.identity.revision === report.features.models.find(m => m.id === 'fastq4').revision,
    'stale stress model')
}
