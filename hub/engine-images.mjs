import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import { fromHub } from './checkout.mjs'
const { engineEntries, groups } = await import(fromHub('tools/engine-images.mjs'))

const targets = { 75: 'portable', 120: 'native' }
const base = { schema: 1, engine: 'fastdemo', family: 'demo', targets }
test('one package per managed target, one per primary for shared libraries', () => {
  assert.deepEqual(
    groups(base, [120, 75, 75]).map((g) => g.sm),
    [75, 120],
  )
  assert.deepEqual(groups({ ...base, primary: 120 }, [120, 75]), [{ sm: 120, images: [75, 120] }])
  assert.throws(() => groups({ ...base, primary: 120 }, [75]), /primary/)
  assert.throws(() => groups(base, [60]), /SM60/)
  assert.throws(() => groups(base, [70]), /SM70/)
})

test('packaging verifies every image and the advertised primary against the exact files', (t) => {
  const root = mkdtempSync(join(tmpdir(), 'hub-sms-'))
  t.after(() => rmSync(root, { recursive: true, force: true }))
  let spec = JSON.stringify({ ...base, primary: 120, library: 'engine/libdemo.so' })
  let dir = join(root, 'fastdemo', 'sm75-120')
  const hash = (s) => createHash('sha256').update(s).digest('hex')
  mkdirSync(join(dir, 'engine'), { recursive: true })
  mkdirSync(join(root, 'acceptance'))
  writeFileSync(join(root, 'acceptance/default-sms.json'), '{"targets":[75,120]}')
  writeFileSync(join(root, 'acceptance.json'), spec)
  writeFileSync(join(dir, 'fastdemo'), 'exe')
  writeFileSync(join(dir, 'engine/libdemo.so'), 'image')
  const make = () => engineEntries({ repo: root, runtime: root, root, driver: 580 })
  function report(sm, advertised = 120) {
    const folder = join(root, 'reports/fastdemo/sm' + sm)
    mkdirSync(folder, { recursive: true })
    const pass = { status: 'PASS' }
    writeFileSync(
      join(folder, 'report.json'),
      JSON.stringify({
        schema: 1,
        platform: 'Linux',
        engine: 'fastdemo',
        result: 'PASS',
        sm,
        profile: targets[sm],
        exe_sha256: hash('exe'),
        image_sha256: hash('image'),
        manifest: hash(spec),
        description: { schema: 1, engine: 'fastdemo', family: 'demo', sm: advertised },
        checks: { config: pass, image: pass, contract: pass },
      }),
    )
  }
  report(120)
  assert.throws(make, /sm75/)
  report(75, 75)
  assert.throws(make, /stale/)
  report(75)
  assert.deepEqual(
    make().map((p) => p.id),
    ['fastdemo-linux-x86_64-sm120'],
  )
  writeFileSync(join(dir, 'engine/libdemo.so'), 'replaced')
  assert.throws(make, /stale/)
  // A single-target primary must not inherit Runtime's wider release list.
  spec = JSON.stringify({ ...JSON.parse(spec), targets: { 120: 'native' } })
  dir = join(root, 'fastdemo', 'sm120')
  mkdirSync(join(dir, 'engine'), { recursive: true })
  writeFileSync(join(root, 'acceptance.json'), spec)
  writeFileSync(join(dir, 'fastdemo'), 'exe')
  writeFileSync(join(dir, 'engine/libdemo.so'), 'image')
  report(120)
  assert.deepEqual(make()[0].files, [join(dir, 'fastdemo'), join(dir, 'engine/libdemo.so')])
})
