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

let slices
try {
  slices = splitCurriculum(canonical)
} catch (error) {
  errors.push(error instanceof Error ? error.message : String(error))
  slices = { ragMarkdown: '', langgraphMarkdown: '', langsmithMarkdown: '' }
}

const langsmith = slices.langsmithMarkdown
const modules = headingsOutsideFences(langsmith, /^# LangSmith Module [P-U] /)
if (modules.length !== 6) errors.push(`Expected 6 LangSmith modules, found ${modules.length}`)

const chapters = headingsOutsideFences(langsmith, /^## \d+\. /).map((line) =>
  Number(line.replace('## ', '').split('.')[0]),
)
const expected = Array.from({ length: 24 }, (_, index) => index + 61)
if (chapters.join(',') !== expected.join(',')) {
  errors.push(`Expected chapters 61-84, found: ${chapters.join(', ') || 'none'}`)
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

const sections = sectionsOutsideFences(langsmith, /^#{1,2} /).filter(({ heading }) => /^## \d+\. /.test(heading))
if (sections.length !== 24) errors.push(`Expected 24 chapter sections, found ${sections.length}`)

for (const [index, { markdown: section }] of sections.entries()) {
  const number = 61 + index
  const headings = headingsOutsideFences(section, /^### /)
  for (const heading of required) {
    if (!headings.some((text) => text.startsWith(heading))) errors.push(`Chapter ${number} missing ${heading}`)
  }
  if (!section.includes('```mermaid')) errors.push(`Chapter ${number} missing a Mermaid diagram`)
  if (!section.includes('```python') && !section.includes('```powershell')) {
    errors.push(`Chapter ${number} missing a code example`)
  }
  if (!section.includes('examples/langsmith') && !section.includes('course.') && !section.includes('course/')) {
    errors.push(`Chapter ${number} missing a lab reference`)
  }
}

for (const phrase of [
  'LangSmith Crash Course',
  'Observability in LangGraph',
  'Tools in LangGraph',
  'MCP client',
  'RAG using LangGraph',
  'Human-in-the-loop',
  'Subgraphs',
  'LLM memory theory',
  'Short-term memory',
  'Long-term memory',
  'Planning blog-writing agent',
  'Corrective RAG',
  'LANGSMITH_TRACING',
  'traceable',
  'thread_id',
  'MCPAdapter',
  'interrupt',
  'trim_messages',
  'crag_verdict',
]) {
  if (!langsmith.includes(phrase)) errors.push(`Missing source-map topic: ${phrase}`)
}

for (const heading of [
  '## LangSmith interview revision matrix',
  '## LangSmith industry tool selection guide',
  '## LangSmith glossary',
  '## LangSmith reading list and official references',
]) {
  if (!langsmith.includes(heading)) errors.push(`Missing heading: ${heading}`)
}

if (slices.ragMarkdown.includes('## 61. Why AI applications need observability')) {
  errors.push('LangSmith chapter leaked into the RAG slice')
}
if (slices.langgraphMarkdown.includes('## 61. Why AI applications need observability')) {
  errors.push('LangSmith chapter leaked into the LangGraph slice')
}
if (langsmith.includes('## 1. Why naive RAG') || langsmith.includes('## 29. Why LangGraph')) {
  errors.push('Earlier chapter leaked into the LangSmith slice')
}
if (slices.langgraphMarkdown.includes('## LangSmith interview revision matrix')) {
  errors.push('LangSmith appendix leaked into the LangGraph slice')
}

const nav = readFileSync(resolve(root, 'docs-site/src/data/nav.ts'), 'utf8')
const app = readFileSync(resolve(root, 'docs-site/src/App.tsx'), 'utf8')
for (const route of [
  '/langsmith',
  '/langsmith/foundations',
  '/langsmith/tracing',
  '/langsmith/evaluation',
  '/langsmith/integrations',
  '/langsmith/memory',
  '/langsmith/projects',
]) {
  if (!nav.includes(route)) errors.push(`Nav missing ${route}`)
  const appPath = route === '/langsmith' ? 'path="langsmith"' : `path="${route.slice(1)}"`
  if (!app.includes(appPath)) errors.push(`App route missing ${route}`)
}
for (let chapter = 61; chapter <= 84; chapter += 1) {
  if (!nav.includes(`ch-${chapter}`)) errors.push(`Nav missing anchor ch-${chapter}`)
}

if (errors.length) {
  console.error(errors.join('\n'))
  process.exit(1)
}

console.log('LangSmith documentation checks passed.')
