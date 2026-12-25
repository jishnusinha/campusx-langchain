import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { spawnSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import mermaid from 'mermaid'
import { closesFence, openingFence, scanMarkdown } from '../src/lib/curriculum-scan.mjs'
import { headingsOutsideFences } from './curriculum-split.mjs'

const root = resolve(dirname(fileURLToPath(import.meta.url)), '../..')
const lessonPath = resolve(root, 'docs-site/src/content/python-refresher/lesson-1.md')
const markdown = readFileSync(lessonPath, 'utf8')
const nav = readFileSync(resolve(root, 'docs-site/src/data/nav.ts'), 'utf8')
const app = readFileSync(resolve(root, 'docs-site/src/App.tsx'), 'utf8')
const layout = readFileSync(resolve(root, 'docs-site/src/components/Layout.tsx'), 'utf8')
const home = readFileSync(resolve(root, 'docs-site/src/pages/Home.tsx'), 'utf8')
const errors = []

function slugify(text) {
  const chapter = text.match(/^(\d+)\.\s+/)
  if (chapter) return `ch-${chapter[1]}`
  return text
    .toLowerCase()
    .replace(/[`*_]/g, '')
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-|-$/g, '')
}

function pythonExecutable() {
  for (const command of ['python', 'python3', 'py']) {
    const probe = spawnSync(command, command === 'py' ? ['-3', '--version'] : ['--version'], {
      encoding: 'utf8',
    })
    if (probe.status === 0) return command
  }
  return null
}

const requiredH2 = [
  '## Learning roadmap',
  '## Part 1 — Collections, data shapes and loops',
  '## Part 2 — Strings, sets and reusable retrieval functions',
  '## Part 3 — Sorting, lambda functions and Top-K',
  '## Part 4 — Iteration, accumulation and order-preserving deduplication',
  '## Capstone — Reciprocal Rank Fusion from scratch',
  '## Revision clinic — Reusable debugging habits',
]

const h2 = headingsOutsideFences(markdown, /^## /)
if (h2.join('\n') !== requiredH2.join('\n')) {
  errors.push(`Lesson 1 H2 headings are missing or out of order:\n${h2.join('\n')}`)
}

const headingIds = []
for (const line of [...scanMarkdown(markdown)]) {
  if (line.type !== 'line') continue
  const match = /^(#{1,4})\s+(.+)$/.exec(line.text)
  if (!match) continue
  headingIds.push(slugify(match[2]))
}
if (new Set(headingIds).size !== headingIds.length) {
  const seen = new Set()
  const dupes = headingIds.filter((id) => (seen.has(id) ? true : (seen.add(id), false)))
  errors.push(`Duplicate heading IDs: ${[...new Set(dupes)].join(', ')}`)
}

let fence = null
for (const rawLine of markdown.replace(/\r\n/g, '\n').split('\n')) {
  if (fence) {
    if (closesFence(rawLine, fence)) fence = null
  } else {
    fence = openingFence(rawLine)
  }
}
if (fence) errors.push('Lesson 1 has an unclosed Markdown fence')

for (const snippet of [
  'Standalone — Offline',
  'Illustrative Excerpt',
  'reciprocal_rank_fusion',
  '```mermaid',
  '**Hint:**',
  'Practice 1 solution',
  'Complete RRF implementation and tests',
]) {
  if (!markdown.includes(snippet)) errors.push(`Missing preserved lesson content: ${snippet}`)
}

if (!nav.includes('pythonRefresherPath') && !nav.includes("path: '/python-refresher'")) {
  errors.push('Nav missing /python-refresher')
}
if (!nav.includes('pythonRefresherLessons') && !nav.includes("path: '/python-refresher/lesson-1'")) {
  errors.push('Nav missing Lesson 1')
}
if (!nav.includes('pythonRefresherNavItems')) errors.push('Nav missing pythonRefresherNavItems')
if (!app.includes('path="python-refresher"')) errors.push('App missing /python-refresher')
if (!app.includes('path="python-refresher/:lessonSlug"')) errors.push('App missing lesson route')
if (!layout.includes("id: 'python-refresher'")) errors.push('Layout missing Python Refresher curriculum')
if (!home.includes('pythonRefresherPath')) errors.push('Home missing Python Refresher entry')
if (nav.includes("path: '/python-refresher/lesson-2'")) {
  errors.push('Lesson 2 must not be registered yet')
}

const fences = [...scanMarkdown(markdown)].filter((entry) => entry.type === 'fence')
const standalone = []
const illustrative = []
const mermaidCharts = []

for (const entry of fences) {
  const language = entry.info.split(/\s+/, 1)[0] || 'text'
  const classification = entry.info.match(/class="([^"]*)"/)?.[1] ?? ''
  const title = entry.info.match(/title="([^"]*)"/)?.[1] ?? language
  if (language === 'mermaid') mermaidCharts.push(entry.body.replace(/\r\n/g, '\n').trim())
  if (language !== 'python') continue
  if (classification === 'Illustrative Excerpt') {
    illustrative.push(title)
    continue
  }
  if (classification === 'Standalone — Offline') standalone.push({ title, code: entry.body.replace(/\r\n/g, '\n') })
  else errors.push(`Python fence "${title}" is missing Standalone — Offline or Illustrative Excerpt`)
}

if (standalone.length === 0) errors.push('No Standalone — Offline Python snippets found')
if (illustrative.length < 2) errors.push('Expected labeled Illustrative Excerpt snippets')

const python = pythonExecutable()
if (!python) {
  errors.push('Python 3.11+ is required to execute Standalone — Offline snippets')
} else {
  const version = spawnSync(python, python === 'py' ? ['-3', '--version'] : ['--version'], { encoding: 'utf8' })
  const versionText = `${version.stdout} ${version.stderr}`
  const parsed = versionText.match(/Python (\d+)\.(\d+)/)
  if (!parsed || Number(parsed[1]) < 3 || (Number(parsed[1]) === 3 && Number(parsed[2]) < 11)) {
    errors.push(`Python 3.11+ required, found ${versionText.trim()}`)
  }

  const temp = mkdtempSync(join(tmpdir(), 'python-refresher-'))
  try {
    standalone.forEach((snippet, index) => {
      const file = join(temp, `snippet-${index + 1}.py`)
      writeFileSync(file, snippet.code)
      const result = spawnSync(python, python === 'py' ? ['-3', file] : [file], {
        encoding: 'utf8',
        timeout: 15000,
      })
      if (result.status !== 0) {
        errors.push(
          `Standalone snippet failed: ${snippet.title}\n${result.stderr || result.stdout || 'no output'}`,
        )
      }
    })

    const rrf = standalone.find((snippet) => snippet.title === 'Complete RRF implementation and tests')
    if (!rrf) {
      errors.push('Missing complete RRF implementation snippet')
    } else {
      const extra = `${rrf.code}

rankings = [["A", "B", "A", "C"], ["B", "D", "A"]]
assert reciprocal_rank_fusion([["A", "A", "B"]]) == ["A", "B"]
assert reciprocal_rank_fusion([["B"], ["A"]]) == ["A", "B"]
assert reciprocal_rank_fusion(rankings, top_k=0) == []
assert reciprocal_rank_fusion([]) == []
assert reciprocal_rank_fusion([[]]) == []
first = reciprocal_rank_fusion(rankings)
second = reciprocal_rank_fusion([["Z"]])
third = reciprocal_rank_fusion(rankings)
assert first == ["B", "A", "D"]
assert second == ["Z"]
assert third == first
assert rankings == [["A", "B", "A", "C"], ["B", "D", "A"]]
`
      const file = join(temp, 'rrf-extra.py')
      writeFileSync(file, extra)
      const result = spawnSync(python, python === 'py' ? ['-3', file] : [file], {
        encoding: 'utf8',
        timeout: 15000,
      })
      if (result.status !== 0) {
        errors.push(`RRF extra assertions failed\n${result.stderr || result.stdout || 'no output'}`)
      }
    }
  } finally {
    rmSync(temp, { recursive: true, force: true })
  }
}

mermaid.initialize({ startOnLoad: false, securityLevel: 'strict' })
for (const [index, chart] of mermaidCharts.entries()) {
  try {
    await mermaid.parse(chart)
  } catch (error) {
    errors.push(`Mermaid diagram ${index + 1}: ${error instanceof Error ? error.message : String(error)}`)
  }
}

if (errors.length) {
  console.error(errors.join('\n\n'))
  process.exit(1)
}

console.log(
  `Python Refresher documentation checks passed (${standalone.length} standalone snippets, ${illustrative.length} illustrative excerpts).`,
)
