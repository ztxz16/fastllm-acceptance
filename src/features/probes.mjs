import { randomInt } from 'node:crypto'
import { deflateSync, crc32 } from 'node:zlib'
import { setTimeout as sleep } from 'node:timers/promises'
import { check, signal } from '../process.mjs'
import { poll } from '../hub.mjs'
import { penalties, penaltyBody } from './penalties.mjs'

const user = (content) => ({ role: 'user', content })
const prompt = (s) => [user(s)]
const nonempty = (s) => typeof s === 'string' && s.length > 0

// Use a fresh, private Hub. Never serialize credentials or untrusted response text into a report.
export async function client({ call, url }, item) {
  await call('api.configure', { enabled: true })
  const { key } = await call('api.key', {})
  check(nonempty(key), 'missing private API key')
  const send = (route, body, cancel) =>
    fetch(url + 'v1/' + route, {
      method: body ? 'POST' : 'GET',
      headers: { authorization: 'Bearer ' + key, 'content-type': 'application/json' },
      body: body ? JSON.stringify(body) : undefined,
      signal: AbortSignal.any([signal, AbortSignal.timeout(90000), ...(cancel ? [cancel] : [])]),
      redirect: 'error',
    })
  async function request(route, body, cancel) {
    const response = await send(route, body, cancel)
    if (!response.ok) {
      await response.body?.cancel()
      throw new Error(route + ' HTTP ' + response.status)
    }
    return response
  }
  const get = async (route, cancel) => (await request(route, undefined, cancel)).json()
  let completed = 0
  const raw = (messages, extra = {}, cancel) =>
    request(
      'chat/completions',
      {
        model: item.id,
        temperature: 0,
        max_tokens: 256,
        messages,
        reasoning_effort: item.engine === 'fastnano' ? 'low' : 'none',
        ...extra,
      },
      cancel,
    )
  const chat = async (messages, extra = {}, cancel) => {
    const res = await raw(messages, extra, cancel)
    const body = await res.text()
    const result = parseAnswer(extra.stream ? parseStream(body) : JSON.parse(body), item.id)
    completed++
    return result
  }
  const checkPenalties = async () => {
    // Hub samples the local engine asynchronously. Never compare the same cached sample twice.
    const stats = async (after = 0) => {
      const { native } = await poll(
        () => get('metrics'),
        (m) => m.native?.requests && m.native_at > after,
        8000,
        120,
      )
      return native.requests
    }
    const result = await penalties(
      item.engine,
      (fields) => send('chat/completions', penaltyBody(item.id, fields)),
      stats,
    )
    completed += result.accepted
    return result
  }
  return { get, chat, raw, call, checkPenalties, completed: () => completed }
}

export function parseStream(body) {
  const frames = body
    .split(/\r?\n/)
    .filter((s) => s.startsWith('data:'))
    .map((s) => s.slice(5).trim())
  check(frames.pop() === '[DONE]', 'missing SSE terminator')
  let content = '',
    finish,
    usage,
    model
  for (const frame of frames) {
    const event = JSON.parse(frame)
    check(!event.error && (!model || !event.model || event.model === model), 'SSE error or model changed')
    model ??= event.model
    const c = event.choices?.[0]
    if (c?.delta?.content) {
      check(!finish && typeof c.delta.content === 'string', 'bad SSE ordering')
      content += c.delta.content
    }
    if (c?.finish_reason) {
      check(!finish, 'duplicate SSE finish')
      finish = c.finish_reason
    }
    if (event.usage) usage = event.usage
  }
  check(nonempty(content), 'missing stream content')
  return { model, usage, choices: [{ message: { content }, finish_reason: finish }] }
}

export function parseAnswer(body, id) {
  const c = body.choices?.[0],
    usage = body.usage
  check(
    !body.error && body.choices?.length === 1 && c?.message && nonempty(c.finish_reason),
    'incomplete answer',
  )
  check(!body.model || body.model === id, 'wrong response model')
  check(
    Number.isSafeInteger(usage?.prompt_tokens) &&
      usage.prompt_tokens > 0 &&
      Number.isSafeInteger(usage.completion_tokens) &&
      usage.completion_tokens > 0 &&
      usage.total_tokens === usage.prompt_tokens + usage.completion_tokens,
    'invalid token counts',
  )
  const cached = usage.prompt_tokens_details?.cached_tokens
  if (cached != null)
    check(
      Number.isSafeInteger(cached) && cached >= 0 && cached <= usage.prompt_tokens,
      'invalid cached tokens',
    )
  return {
    text: c.message.content?.trim(),
    message: c.message,
    finish: c.finish_reason,
    cached,
    input: usage.prompt_tokens,
    output: usage.completion_tokens,
  }
}

function expectText(r, expected) {
  check(
    ['stop', 'eos'].includes(r.finish) && r.text === expected,
    'expected exact answer ' + expected + ', finish=' + r.finish + ', output tokens=' + r.output,
  )
}
const stream = { stream: true, stream_options: { include_usage: true } }
const number = () => String(randomInt(10000, 100000))

export async function shortAnswer({ chat }) {
  const r = await chat(prompt('Compute 19 + 23. Reply with just the integer, no punctuation.'))
  expectText(r, '42')
  return { answer: r.text, input: r.input, output: r.output }
}

export async function multiTurn({ chat }) {
  const code = number()
  const r = await chat(
    [
      user('请记住编号 ' + code + '，先回答收到。'),
      { role: 'assistant', content: '收到' },
      user('刚才的编号是多少？只输出五位数字。'),
    ],
    stream,
  )
  expectText(r, code)
  return { input: r.input, output: r.output }
}

export async function toolRoundTrip({ chat }, engine) {
  const fn = 'read_ticket'
  const tools = [
    {
      type: 'function',
      function: {
        name: fn,
        description: 'Returns the current private code for one ticket.',
        parameters: { type: 'object', properties: { ticket: { type: 'string' } }, required: ['ticket'] },
      },
    },
  ]
  const messages = prompt(
    'Use read_ticket with ticket "A17" exactly once. After you get the result reply with only the five-digit code.',
  )
  const forced = !['fastmuse', 'fastdsv41'].includes(engine)
  const r = await chat(messages, { tools, ...(forced ? { tool_choice: 'required' } : {}) })
  const calls = r.message.tool_calls,
    call = calls?.[0]
  check(
    r.finish === 'tool_calls' &&
      calls?.length === 1 &&
      nonempty(call.id) &&
      call.type === 'function' &&
      call.function?.name === fn &&
      typeof call.function.arguments === 'string',
    'invalid function call',
  )
  const args = JSON.parse(call.function.arguments)
  check(args?.ticket === 'A17' && Object.keys(args).length === 1, 'incorrect tool arguments')
  // A fresh value is generated only after validation. No external tools are executed.
  const code = number()
  const result = await chat(
    [
      ...messages,
      { role: 'assistant', content: r.message.content ?? '', tool_calls: calls },
      { role: 'tool', tool_call_id: call.id, content: JSON.stringify({ code }) },
    ],
    { tools, tool_choice: 'none' },
  )
  expectText(result, code)
  return { function: fn, forced, paired: true }
}

export async function prefix({ chat }) {
  const msg = prompt(
    'This is a unique document ' +
      number() +
      '. ' +
      'The warehouse stores parts in red boxes. '.repeat(28) +
      'Reply with exactly the digits 7319, without any other characters.',
  )
  const cold = await chat(msg)
  expectText(cold, '7319')
  const warm = await chat(msg)
  expectText(warm, cold.text)
  check(warm.input === cold.input && warm.cached > (cold.cached ?? 0), 'no additional prefix hit on repeat')
  return { input: cold.input, before: cold.cached, cached: warm.cached }
}

export async function concurrent({ chat, call }) {
  const ids = ['38421', '69753']
  let peak = 0,
    completed = 0
  const jobs = ids.map(async (code) => {
    try {
      const r = await chat(
        prompt('Output exactly these digits 12 times separated by spaces, nothing else: ' + code),
        stream,
      )
      const groups = r.text.match(/\d+/g)
      check(groups?.length >= 2 && groups.every((v) => v === code), 'concurrent answers mixed or missing')
      return r.output
    } finally {
      completed++
    }
  })
  const done = Promise.allSettled(jobs)
  try {
    for (let i = 0; i < 100 && !completed; i++) {
      peak = Math.max(peak, (await call('api.state', {})).active)
      if (peak >= 2) break
      await sleep(10)
    }
  } finally {
    await done
  }
  const outputs = await Promise.all(jobs)
  check(peak === 2, 'simultaneous requests not observed')
  return { peak, outputs }
}

export async function cancelAndRefill({ raw, call, chat, get, completed }) {
  const stats = async () => (await get('metrics')).native
  const before = await poll(
    stats,
    (s) => s?.requests?.active === 0 && s.requests.succeeded >= completed(),
    8000,
    100,
  )
  const controller = new AbortController()
  const r = await raw(
    prompt('Count by ones from 1 to 5000 in a numbered list.'),
    { stream: true, max_tokens: 1024 },
    controller.signal,
  )
  const reader = r.body.getReader()
  try {
    const first = await reader.read()
    check(!first.done && !new TextDecoder().decode(first.value).includes('[DONE]'), 'stream already complete')
  } finally {
    controller.abort()
    await reader.cancel().catch(() => {})
  }
  await poll(
    () => call('api.state', {}),
    (s) => s.active === 0,
    15000,
    50,
  )
  const after = await poll(
    stats,
    (s) =>
      s?.instance === before.instance &&
      s.requests.active === 0 &&
      s.requests.failed > before.requests.failed,
    15000,
    100,
  )
  check(
    after.requests.failed === before.requests.failed + 1 &&
      after.requests.succeeded === before.requests.succeeded &&
      after.tokens.output === before.tokens.output,
    'unexpected request accounting during cancellation',
  )
  const next = await chat(prompt('Compute 12 + 5. Reply with only the integer.'))
  expectText(next, '17')
  return { released: true, interrupted: 1, answer: next.text }
}

function u32(value) {
  const b = Buffer.alloc(4)
  b.writeUInt32BE(value)
  return b
}
function chunk(name, data) {
  const bytes = Buffer.concat([Buffer.from(name), data])
  return Buffer.concat([u32(data.length), bytes, u32(crc32(bytes))])
}
export function solidPNG(rgb) {
  const n = 224
  const row = Buffer.alloc(n * 3 + 1)
  row.fill(Buffer.from(rgb), 1)
  const data = Buffer.concat(Array(n).fill(row))
  return Buffer.concat([
    Buffer.from('89504e470d0a1a0a', 'hex'),
    chunk('IHDR', Buffer.concat([u32(n), u32(n), Buffer.from([8, 2, 0, 0, 0])])),
    chunk('IDAT', deflateSync(data)),
    chunk('IEND', Buffer.alloc(0)),
  ]).toString('base64')
}
export async function vision({ chat }) {
  for (const [color, rgb] of [
    ['red', [255, 0, 0]],
    ['blue', [0, 0, 255]],
  ]) {
    const url = 'data:image/png;base64,' + solidPNG(rgb)
    const r = await chat(
      prompt([
        { type: 'image_url', image_url: { url } },
        {
          type: 'text',
          text: 'What is the only color in this image? Answer with one lowercase English word.',
        },
      ]),
    )
    expectText(r, color)
  }
  return { images: 2, differentAnswers: true }
}
