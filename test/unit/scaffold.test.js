import assert from 'node:assert/strict'
import fs from 'node:fs'
import { readFile } from 'node:fs/promises'
import path from 'node:path'
import { describe, it } from 'node:test'
import { fileURLToPath } from 'node:url'

const rootDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..')
const pkg = JSON.parse(await readFile(path.join(rootDir, 'package.json'), 'utf8'))

function isCoveredByFilesWhitelist (relPath, filesWhitelist) {
  const clean = relPath.replace(/^\.\//, '')
  return filesWhitelist.some(entry => {
    if (entry.endsWith('/')) {
      return clean.startsWith(entry)
    }
    return clean === entry
  })
}

describe('package scaffold invariants', () => {
  it('enforces single mlx-core dependency, ESM mode, and matching author in LICENSE', async () => {
    assert.equal(pkg.name, 'mlx-nn')
    assert.equal(pkg.version, '0.1.1')
    assert.equal(pkg.homepage, 'https://github.com/ivoputzer/mlx-nn#readme')
    assert.equal(pkg.repository?.url, 'git+https://github.com/ivoputzer/mlx-nn.git')
    assert.equal(pkg.bugs?.url, 'https://github.com/ivoputzer/mlx-nn/issues')
    assert.equal(pkg.type, 'module')
    assert.equal(pkg.license, 'MIT')
    assert.deepEqual(pkg.dependencies, { 'mlx-core': '^1.1.0' })
    assert.deepEqual(pkg.os, ['darwin'])
    assert.deepEqual(pkg.cpu, ['arm64'])
    assert.equal(pkg.engines?.node, '>=24.0.0')

    const licenseText = await readFile(path.join(rootDir, 'LICENSE'), 'utf8')
    assert.match(licenseText, /^MIT License/m)
    assert.equal(
      pkg.author,
      'Ivo von Putzer Reibegg <ivo.putzer@gmail.com> (https://github.com/ivoputzer)'
    )
    assert.match(licenseText, /Copyright \(c\) 2026 Ivo von Putzer Reibegg/)
  })

  it('forbids typescript toolchain clutter in package.json and repository tree', () => {
    for (const field of ['dependencies', 'devDependencies', 'peerDependencies', 'optionalDependencies']) {
      const deps = pkg[field] ?? {}
      assert.equal(Object.hasOwn(deps, 'typescript'), false, `${field} must not include typescript`)
      assert.equal(Object.hasOwn(deps, '@types/node'), false, `${field} must not include @types/node`)
    }
    assert.equal(Object.hasOwn(pkg.scripts ?? {}, 'typecheck'), false)
    assert.equal(fs.existsSync(path.join(rootDir, 'tsconfig.json')), false)
    assert.equal(fs.existsSync(path.join(rootDir, 'test', 'types')), false)
  })

  it('maps every exports subpath to existing .js and .d.ts files covered by files whitelist', () => {
    assert.ok(Array.isArray(pkg.files) && pkg.files.length > 0)
    const exportEntries = Object.entries(pkg.exports ?? {})
    assert.deepEqual(
      exportEntries.map(([subpath]) => subpath),
      ['.', './layers', './losses', './optimizers', './io']
    )

    for (const [subpath, target] of exportEntries) {
      assert.ok(target.types?.endsWith('.d.ts'), `${subpath} must declare .d.ts types`)
      assert.ok(target.default?.endsWith('.js'), `${subpath} must declare .js default`)
      assert.equal(fs.existsSync(path.join(rootDir, target.types)), true, `Missing ${target.types}`)
      assert.equal(fs.existsSync(path.join(rootDir, target.default)), true, `Missing ${target.default}`)
      assert.equal(
        isCoveredByFilesWhitelist(target.types, pkg.files),
        true,
        `${target.types} must be covered by package.json "files"`
      )
      assert.equal(
        isCoveredByFilesWhitelist(target.default, pkg.files),
        true,
        `${target.default} must be covered by package.json "files"`
      )
    }
  })

  it('defines macOS CD workflow with OIDC trusted publishing and GitHub release creation', async () => {
    const cdYaml = await readFile(path.join(rootDir, '.github', 'workflows', 'cd.yml'), 'utf8')
    assert.match(cdYaml, /runs-on:\s*macos-latest/)
    assert.match(cdYaml, /contents:\s*write/)
    assert.match(cdYaml, /id-token:\s*write/)
    assert.match(
      cdYaml,
      /environment:\s*\$\{\{\s*github\.event_name == 'push' && github\.ref == 'refs\/heads\/main' && 'npm' \|\| (?:''|null)\s*\}\}/
    )
    assert.match(cdYaml, /npm publish --provenance --access public/)
    assert.match(cdYaml, /gh release create/)
    assert.doesNotMatch(cdYaml, /typecheck/)
  })
})
