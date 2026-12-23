import { readFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { headingsOutsideFences, sectionsOutsideFences, splitCurriculum } from './curriculum-split.mjs'

const root = resolve(dirname(fileURLToPath(import.meta.url)), '../..')
const canonical = readFileSync(resolve(root, 'advanced-rag-engineering.md'), 'utf8')
const website = readFileSync(resolve(root, 'docs-site/src/content/advanced-rag.md'), 'utf8')
const errors = []

if (canonical !== website) {
  errors.push('combined curriculum copies have diverged')
}

let langgraph = ''
try {
  langgraph = splitCurriculum(canonical).langgraphMarkdown
} catch (error) {
  errors.push(error instanceof Error ? error.message : String(error))
}

const modules = headingsOutsideFences(langgraph, /^# LangGraph Module [H-O] /)
if (modules.length !== 8) errors.push(`Expected 8 LangGraph modules, found ${modules.length}`)

const chapters = headingsOutsideFences(langgraph, /^## \d+\. /).map((line) =>
  Number(line.replace('## ', '').split('.')[0]),
)
const expected = Array.from({ length: 32 }, (_, index) => index + 29)
if (chapters.join(',') !== expected.join(',')) {
  errors.push(`Expected chapters 29-60, found: ${chapters.join(', ') || 'none'}`)
}

const required = [
  '### Learning outcomes and prerequisites',
  '### Problem',
  '### Intuition and analogy',
  '### Diagram',
  '### Setup and minimal example',
  '### Line-by-line walkthrough',
  '### Dry run',
  '### Industry implementation',
  '### Common errors',
  '### Exercises',
  '### Interview questions',
  '### Recap',
  '### References and verification',
]

const sections = sectionsOutsideFences(langgraph, /^#{1,2} /).filter(({ heading }) => /^## \d+\. /.test(heading))
if (sections.length !== 32) errors.push(`Expected 32 chapter sections, found ${sections.length}`)

for (const [index, { markdown: section }] of sections.entries()) {
  const number = 29 + index
  const headings = headingsOutsideFences(section, /^### /)
  for (const heading of required) {
    if (!headings.some((text) => text.startsWith(heading))) errors.push(`Chapter ${number} missing ${heading}`)
  }
  if (!section.includes('```mermaid')) errors.push(`Chapter ${number} missing a Mermaid diagram`)
  if (!section.includes('```python')) errors.push(`Chapter ${number} missing a Python example`)
  if (!section.includes('examples/langgraph') && !section.includes('course/')) {
    errors.push(`Chapter ${number} missing a lab reference`)
  }
}

for (const phrase of [
  'LangChain vs LangGraph',
  'prompt chaining',
  'cricket',
  'quadratic',
  'evaluator',
  'add_messages',
  'time travel',
  'Streamlit',
  'Streaming',
  'SQLite',
  'Send',
  'interrupt',
  'MCP',
]) {
  if (!langgraph.toLowerCase().includes(phrase.toLowerCase()) && !langgraph.includes(phrase)) {
    errors.push(`Missing source-map topic: ${phrase}`)
  }
}

for (const heading of [
  '## LangGraph interview revision matrix',
  '## LangGraph industry tool selection guide',
  '## LangGraph glossary',
  '## LangGraph reading list and official references',
]) {
  if (!langgraph.includes(heading)) errors.push(`Missing heading: ${heading}`)
}

const rag = splitCurriculum(canonical).ragMarkdown
if (rag.includes('## 29. Why LangGraph')) {
  errors.push('LangGraph chapter leaked into the RAG slice')
}
if (langgraph.includes('## 1. Why naive RAG')) {
  errors.push('RAG chapter leaked into the LangGraph slice')
}

const nav = readFileSync(resolve(root, 'docs-site/src/data/nav.ts'), 'utf8')
const app = readFileSync(resolve(root, 'docs-site/src/App.tsx'), 'utf8')
for (const route of [
  '/langgraph',
  '/langgraph/foundations',
  '/langgraph/workflows',
  '/langgraph/persistence',
  '/langgraph/chat-application',
  '/langgraph/agents',
  '/langgraph/rag-memory',
  '/langgraph/quality',
  '/langgraph/production',
]) {
  if (!nav.includes(`path: '${route}'`) && route !== '/langgraph') {
    if (!nav.includes(route)) errors.push(`Nav missing ${route}`)
  }
  const appPath = route === '/langgraph' ? 'path="langgraph"' : `path="${route.slice(1)}"`
  if (!app.includes(appPath) && !app.includes(`path="${route.slice(1)}"`)) {
    errors.push(`App route missing ${route}`)
  }
}
for (let chapter = 29; chapter <= 60; chapter += 1) {
  if (!nav.includes(`ch-${chapter}`)) errors.push(`Nav missing anchor ch-${chapter}`)
}

if (errors.length) {
  console.error(errors.join('\n'))
  process.exit(1)
}

console.log('LangGraph documentation checks passed.')
