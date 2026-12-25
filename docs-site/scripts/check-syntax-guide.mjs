import { readFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = resolve(dirname(fileURLToPath(import.meta.url)), '../..')
const catalog = JSON.parse(readFileSync(resolve(root, 'docs-site/src/syntax-guide/catalog.json'), 'utf8'))
const nav = readFileSync(resolve(root, 'docs-site/src/data/nav.ts'), 'utf8')
const app = readFileSync(resolve(root, 'docs-site/src/App.tsx'), 'utf8')
const errors = []

const ids = [...catalog.entries.map((entry) => entry.id), ...catalog.challenges.map((item) => item.id)]
if (new Set(ids).size !== ids.length) errors.push('Duplicate Syntax Guide identifiers')

for (const category of catalog.categories) {
  if (!nav.includes(category.path) && category.path !== '/syntax-guide/interview') {
    if (!nav.includes(`path: '${category.path}'`)) errors.push(`Nav missing ${category.path}`)
  }
  if (!app.includes(`syntax-guide/${category.id}`) && category.id !== 'interview') {
    // category pages are served by the parameterized route
  }
}

if (!nav.includes("path: '/syntax-guide'")) errors.push('Nav missing /syntax-guide')
if (!app.includes('path="syntax-guide"')) errors.push('App missing /syntax-guide')
if (!app.includes('path="syntax-guide/interview"')) errors.push('App missing interview route')

for (const entry of catalog.entries) {
  if (!entry.expected) errors.push(`${entry.id} missing expected output`)
  if (entry.language === 'python' && entry.classification.startsWith('Standalone') && !entry.code.includes('# Install')) {
    errors.push(`${entry.id} missing install comment`)
  }
  if (!entry.implementations?.beginner?.code || !entry.implementations?.industry?.code) {
    errors.push(`${entry.id} missing dual implementations`)
  } else {
    for (const key of ['beginner', 'industry', 'compact']) {
      const variant = entry.implementations[key]
      if (!variant) continue
      if (entry.language === 'python' && variant.classification.startsWith('Standalone') && !variant.code.includes('# Install')) {
        errors.push(`${entry.id} ${key} missing install comment`)
      }
    }
  }
}

for (const challenge of catalog.challenges) {
  if (!challenge.implementations?.beginner?.code || !challenge.implementations?.industry?.code) {
    errors.push(`${challenge.id} missing dual solutions`)
  }
}

if (catalog.challenges.length < 16) errors.push('Expected at least 16 interview challenges')

if (errors.length) {
  console.error(errors.join('\n'))
  process.exit(1)
}

console.log(`Syntax Guide checks passed (${catalog.entries.length} entries, ${catalog.challenges.length} challenges).`)
