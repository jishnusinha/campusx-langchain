import { readFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { headingsOutsideFences, splitCurriculum } from './curriculum-split.mjs'

const root = resolve(dirname(fileURLToPath(import.meta.url)), '../..')
const canonicalFull = readFileSync(resolve(root, 'advanced-rag-engineering.md'), 'utf8')
const websiteFull = readFileSync(resolve(root, 'docs-site/src/content/advanced-rag.md'), 'utf8')

const errors = []
if (canonicalFull !== websiteFull) {
  errors.push('advanced-rag-engineering.md and docs-site/src/content/advanced-rag.md have diverged')
}

let canonical = canonicalFull
try {
  canonical = splitCurriculum(canonicalFull).ragMarkdown
} catch (error) {
  errors.push(error instanceof Error ? error.message : String(error))
}

const chapters = headingsOutsideFences(canonical, /^## \d+\. /).map((line) => Number(line.match(/\d+/)[0]))
const expected = Array.from({ length: 28 }, (_, index) => index + 1)
if (chapters.join(',') !== expected.join(',')) {
  errors.push(`Expected chapters 1-28, found: ${chapters.join(', ') || 'none'}`)
}

const modules = headingsOutsideFences(canonical, /^# Module [A-G] /)
if (modules.length !== 7) {
  errors.push(`Expected 7 modules, found ${modules.length}`)
}

for (const heading of [
  '## Two ways to learn every technique',
  '## Interview revision matrix',
  '## Industry tool selection guide',
  '## Reading list and official references',
]) {
  if (!canonical.includes(heading)) errors.push(`Missing heading: ${heading}`)
}

const deepDives = headingsOutsideFences(canonical, /^### Dual-path deep dive:/)
if (deepDives.length !== 28) {
  errors.push(`Expected 28 dual-path deep dives, found ${deepDives.length}`)
}

for (const snippet of [
  'def semantic_groups',
  'def retrieve_parents',
  'def rrf(',
  'def capstone(',
  'ParentDocumentRetriever',
  'EnsembleRetriever',
]) {
  if (!canonical.includes(snippet)) errors.push(`Missing preserved or required snippet: ${snippet}`)
}

if (errors.length) {
  console.error(errors.join('\n'))
  process.exit(1)
}

console.log('Advanced RAG documentation checks passed.')
