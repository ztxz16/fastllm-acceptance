import { readFileSync } from 'node:fs'
import Ajv from 'ajv'
import { fromHub } from './checkout.mjs'

const ajv = new Ajv({ strict: true })
const schema = (name) =>
  ajv.compile(JSON.parse(readFileSync(fromHub('spec/' + name + '.v1.schema.json'), 'utf8')))
export const capabilities = schema('engine')
export const snapshot = schema('metrics')
