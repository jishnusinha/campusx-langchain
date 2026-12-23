import { readFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import mermaid from 'mermaid'
import { scanMarkdown } from '../src/lib/curriculum-scan.mjs'

const root = resolve(dirname(fileURLToPath(import.meta.url)), '../..')
const markdown = readFileSync(resolve(root, 'docs-site/src/content/advanced-rag.md'), 'utf8')
const charts = [...scanMarkdown(markdown)]
  .filter((entry) => entry.type === 'fence' && entry.info.split(/\s+/, 1)[0] === 'mermaid')
  .map((entry) => entry.body.replace(/\r\n/g, '\n').trim())

mermaid.initialize({ startOnLoad: false, securityLevel: 'strict' })

const failures = []
for (const [index, chart] of charts.entries()) {
  try {
    await mermaid.parse(chart)
  } catch (error) {
    failures.push(`diagram ${index + 1}: ${error instanceof Error ? error.message : String(error)}\n${chart}`)
  }
}

if (failures.length) {
  console.error(failures.join('\n\n'))
  process.exit(1)
}

console.log(`Parsed ${charts.length} Mermaid diagrams successfully.`)
