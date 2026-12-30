import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { describe, it } from 'node:test'
import { fileURLToPath } from 'node:url'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const ROOT = path.resolve(__dirname, '../..')

describe('Package Subpath Exports & TypeScript Declaration Parity', () => {
  it('encapsulates private lib/_internal.js with ERR_PACKAGE_PATH_NOT_EXPORTED', async () => {
    await assert.rejects(
      () => import('mlx-nn/lib/_internal.js'),
      err => err.code === 'ERR_PACKAGE_PATH_NOT_EXPORTED'
    )
  })

  it('exposes clean runtime exports across all 5 documented entrypoints matching .d.ts', async () => {
    const rootMod = await import('mlx-nn')
    const layersMod = await import('mlx-nn/layers')
    const lossesMod = await import('mlx-nn/losses')
    const optimizersMod = await import('mlx-nn/optimizers')
    const ioMod = await import('mlx-nn/io')

    const indexDts = fs.readFileSync(path.join(ROOT, 'index.d.ts'), 'utf8')
    const layersDts = fs.readFileSync(path.join(ROOT, 'lib/layers.d.ts'), 'utf8')
    const lossesDts = fs.readFileSync(path.join(ROOT, 'lib/losses.d.ts'), 'utf8')
    const optimizersDts = fs.readFileSync(path.join(ROOT, 'lib/optimizers.d.ts'), 'utf8')
    const ioDts = fs.readFileSync(path.join(ROOT, 'lib/io.d.ts'), 'utf8')

    for (const key of Object.keys(rootMod)) {
      assert.ok(
        indexDts.includes(key),
        `Root runtime export "${key}" must be declared in index.d.ts`
      )
    }
    for (const key of Object.keys(layersMod)) {
      assert.ok(
        layersDts.includes(key),
        `mlx-nn/layers export "${key}" must be re-exported in lib/layers.d.ts`
      )
    }
    for (const key of Object.keys(lossesMod)) {
      assert.ok(
        lossesDts.includes(key),
        `mlx-nn/losses export "${key}" must be re-exported in lib/losses.d.ts`
      )
    }
    for (const key of Object.keys(optimizersMod)) {
      assert.ok(
        optimizersDts.includes(key),
        `mlx-nn/optimizers export "${key}" must be re-exported in lib/optimizers.d.ts`
      )
    }
    for (const key of Object.keys(ioMod)) {
      assert.ok(
        ioDts.includes(key),
        `mlx-nn/io export "${key}" must be re-exported in lib/io.d.ts`
      )
    }

    assert.equal(rootMod.version, '0.1.1')
  })
})
