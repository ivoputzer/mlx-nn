import assert from 'node:assert/strict'
import { execFile } from 'node:child_process'
import path from 'node:path'
import { describe, it } from 'node:test'
import { fileURLToPath } from 'node:url'
import { promisify } from 'node:util'
import { isMetalAvailable } from 'mlx-core'

const execFileAsync = promisify(execFile)
const ROOT_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..')

const EXAMPLES = [
  'examples/01-mlp-compiled-train.js',
  'examples/02-quantized-transformer-kvcache.js',
  'examples/03-qlora-adapter-surgery.js',
  'examples/04-safetensors-sharded-roundtrip.js',
  'examples/05-whisper-conv-audio-encoder.js',
  'examples/06-vision-unet-vae-block.js',
  'examples/07-contrastive-biencoder.js'
]

describe('examples/ end-to-end integration smoke suite (01-07)', () => {
  for (const file of EXAMPLES) {
    it(`executes ${file} cleanly with 0 B leaked Unified Memory`, async () => {
      const scriptPath = path.join(ROOT_DIR, file)
      const { stdout, stderr } = await execFileAsync(process.execPath, [scriptPath], {
        cwd: ROOT_DIR,
        timeout: 30_000,
        maxBuffer: 8 * 1024 * 1024
      })

      assert.equal(stderr, '', `Expected empty stderr from ${file}, got:\n${stderr}`)
      if (!isMetalAvailable()) {
        assert.match(stdout, /Skipping .*no Apple Silicon Metal GPU device accessible\./)
        return
      }

      assert.match(
        stdout,
        /activeDelta=0 B/,
        `Expected ${file} output to confirm 0 B Unified Memory delta, got:\n${stdout}`
      )
    })
  }
})
