import { check } from '../process.mjs'

export function penaltyBody(model, fields) {
  return {
    model,
    messages: [{ role: 'user', content: 'Hello' }],
    max_tokens: 1,
    temperature: 0,
    ...fields,
  }
}

export function nativePenalties(base, caps, stats) {
  const post = (fields) =>
    fetch(base + '/v1/chat/completions', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(penaltyBody(caps.model, fields)),
      redirect: 'error',
      signal: AbortSignal.timeout(60000),
    })
  return penalties(caps.engine, post, stats)
}

// The same requests exercise the native server and the authenticated Hub gateway.
export async function penalties(engine, post, stats) {
  const scaling = engine === 'fastq4' || engine === 'fastdsv41'
  check(scaling || ['fastnano', 'fastmuse', 'fasthy4flash'].includes(engine), 'unknown penalty policy')
  const invalid = [
    { frequency_penalty: 0.5 },
    { frequency_penalty: -0.5, stream: true },
    { frequency_penalty: 1e-60 },
    { presence_penalty: 0.5 },
    { presence_penalty: -0.5 },
    { frequency_penalty: 0.2, repetition_penalty: 1 },
    { frequency_penalty: '0' },
    { presence_penalty: false },
    ...[0, -1, '1', 1e-60, 1e60].map((repetition_penalty) => ({ repetition_penalty })),
  ]
  if (!scaling)
    for (const repetition_penalty of [0.5, 1.2, 1.00000001]) invalid.push({ repetition_penalty })
  const valid = [
    { frequency_penalty: null, presence_penalty: null, repetition_penalty: null },
    { frequency_penalty: 0, presence_penalty: 0, repetition_penalty: 1 },
  ]
  if (scaling) valid.push({ repetition_penalty: 1.2 })

  const before = await stats()
  check(before.active === 0 && Number.isSafeInteger(before.started), 'expected idle engine')
  for (const fields of invalid) {
    const res = await post(fields)
    const body = await res.text()
    check(res.status === 400, JSON.stringify(fields) + ' expected 400, got ' + res.status)
    check(JSON.parse(body)?.error, 'missing error for ' + JSON.stringify(fields))
  }
  const after = await stats(Date.now())
  check(after.started === before.started && after.active === 0, 'invalid penalties reached generation')
  for (const fields of valid) {
    const res = await post(fields)
    const body = await res.text()
    check(res.status === 200, JSON.stringify(fields) + ' expected 200, got ' + res.status)
    const reply = JSON.parse(body)
    check(!reply.error && reply.choices?.[0]?.message && reply.usage?.completion_tokens > 0, 'empty penalty probe')
  }
  return { accepted: valid.length, rejected: invalid.length, scaling }
}
