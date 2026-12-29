// Short native check for a dedicated idle engine. No npm dependencies.
import assert from 'node:assert/strict'
import { nativePenalties } from '../src/features/penalties.mjs'

const [base, engine] = process.argv.slice(2)
assert.match(base ?? '', /^http:\/\/127\.0\.0\.1:\d+$/)
const options = () => ({ redirect: 'error', signal: AbortSignal.timeout(60000) })
async function get(path) {
  const res = await fetch(base + path, options())
  const body = await res.json()
  assert.equal(res.status, 200)
  return body
}
const caps = await get('/v1/capabilities')
assert.equal(caps.engine, engine)
const stats = async () => {
  const state = await get('/metrics')
  assert.equal(state.instance, caps.instance)
  return state.requests
}
console.log(JSON.stringify({ engine, ...(await nativePenalties(base, caps, stats)) }))
