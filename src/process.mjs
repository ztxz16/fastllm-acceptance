import { spawn } from 'node:child_process'
import { once } from 'node:events'
import { setTimeout as sleep } from 'node:timers/promises'
import { createHash } from 'node:crypto'
import { createReadStream } from 'node:fs'

export const check = (condition, reason) => {
  if (!condition) throw new Error(reason)
}
export async function digest(path) {
  const hash = createHash('sha256')
  for await (const chunk of createReadStream(path)) hash.update(chunk)
  return hash.digest('hex')
}

// Separate process groups keep the Hub's descendants under the runner's lifetime.
const active = new Set()
const abort = new AbortController()
export const signal = abort.signal
function killGroup(child, sig) {
  if (!child.pid) return
  try {
    process.kill(-child.pid, sig)
  } catch (e) {
    if (e.code !== 'ESRCH') throw e
  }
}
export function trapSignals() {
  for (const sig of ['SIGINT', 'SIGTERM', 'SIGHUP']) {
    process.on(sig, () => {
      if (signal.aborted) return
      abort.abort(new Error(sig))
      for (const child of active) killGroup(child, 'SIGTERM')
    })
  }
}
export function start(
  file,
  args,
  { env = {}, timeout = 120000, cwd, clean = false, outputLimit = 1024 * 1024, stderrLimit = 16384, input } = {},
) {
  signal.throwIfAborted()
  const inherited = Object.fromEntries(
    Object.entries(process.env).filter(([key]) => !key.startsWith('FASTLLM_HUB_')),
  )
  const base = clean
    ? { PATH: '/usr/bin:/bin', LANG: 'C.UTF-8', HOME: env.FASTLLM_HUB_HOME ?? cwd ?? '/nonexistent' }
    : inherited
  const child = spawn(file, args, { cwd, env: { ...base, ...env }, detached: true, stdio: 'pipe' })
  child.stdout.setEncoding('utf8')
  child.stderr.setEncoding('utf8')
  active.add(child)
  let stdout = '',
    stderr = '',
    expired = false
  child.stdout.on('data', (chunk) => {
    stdout = (stdout + chunk).slice(-outputLimit)
  })
  child.stderr.on('data', (chunk) => {
    stderr = (stderr + chunk).slice(-stderrLimit)
  })
  child.stdin.on('error', () => {}) // EPIPE when a short-lived helper has already exited.
  if (input !== undefined) child.stdin.end(input)
  const timer = setTimeout(() => {
    expired = true
    killGroup(child, 'SIGKILL')
  }, timeout)
  const done = once(child, 'close')
    .then(
      ([code, sig]) => ({ code, sig }),
      (e) => ({ code: null, sig: e.message }),
    )
    .then((result) => {
      clearTimeout(timer)
      active.delete(child)
      return result
    })
  async function wait() {
    const { code, sig } = await done
    check(
      !expired && code === 0,
      file +
        ' ' +
        (expired ? 'timeout' : 'exit ' + (sig ?? code)) +
        ' ' +
        (stderr.trim() || stdout.trim()).slice(-1700),
    )
    return stdout
  }
  return {
    pid: child.pid,
    wait,
    diagnostics: () => stderr,
    async ready(re) {
      for (let i = 0; i < 300; i++) {
        signal.throwIfAborted()
        const match = stdout.match(re)
        if (match) return match[0]
        if (child.exitCode !== null || child.signalCode !== null || !child.pid) {
          await wait()
          break
        }
        await sleep(50)
      }
      throw new Error(file + ' did not become ready ' + stderr.slice(-500))
    },
    async close(eof = false) {
      if (eof) child.stdin.end()
      else if (active.has(child)) killGroup(child, 'SIGTERM')
      const last = setTimeout(() => killGroup(child, 'SIGKILL'), 5000)
      await done
      clearTimeout(last)
      if (eof) await wait()
    },
  }
}
export async function exec(file, args, opts) {
  return start(file, args, opts).wait()
}
export async function pool(items, n, fn) {
  const queue = items.values()
  let failure
  await Promise.all(
    Array.from({ length: Math.min(items.length, n) }, async () => {
      for (const item of queue) {
        if (failure) return
        try {
          signal.throwIfAborted()
          await fn(item)
        } catch (err) {
          failure ??= err
          return
        }
      }
    }),
  )
  if (failure) throw failure
}
