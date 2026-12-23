import { readFileSync } from 'node:fs'
import { scanMarkdown, splitLlmEvals } from '../src/lib/curriculum-scan.mjs'
import { headingsOutsideFences, sectionsOutsideFences, splitCurriculum } from './curriculum-split.mjs'
import registry from '../src/lib/llmEvalsModules.json' with { type: 'json' }

const canonical = readFileSync(new URL('../../advanced-rag-engineering.md', import.meta.url))
const website = readFileSync(new URL('../src/content/advanced-rag.md', import.meta.url))
const errors = []
if (!canonical.equals(website)) errors.push('Combined curriculum copies have diverged')

const required = [
  'Problem',
  'Learning outcomes and prerequisites',
  'Intuition and analogy',
  'Diagram',
  'Setup and minimal example',
  'Line-by-line walkthrough',
  'Dry run',
  'Industry implementation',
  'Common errors and production trade-offs',
  'Exercises',
  'Interview questions',
  'Recap',
  'References and verification',
]
const chapterHeading = /^## (\d+)\. /

try {
  const { llmEvalsMarkdown } = splitCurriculum(canonical.toString('utf8'))
  const expectedNumbers = Array.from({ length: 28 }, (_, index) => 85 + index)
  const numbers = headingsOutsideFences(llmEvalsMarkdown, chapterHeading)
    .map((heading) => Number(chapterHeading.exec(heading)[1]))
  if (numbers.join(',') !== expectedNumbers.join(',')) {
    errors.push(`Expected chapters 85–112 exactly once and in order; found ${numbers.join(', ') || 'none'}`)
  }

  const ids = registry.modules.map(({ id }) => id)
  if (ids.join(',') !== 'V,W,X,Y,Z,AA') errors.push(`Expected six modules V–AA; found ${ids.join(', ')}`)
  const paths = [registry.path, ...registry.modules.map(({ path }) => path)]
  if (new Set(paths).size !== paths.length || paths.slice(1).some((path) => !path.startsWith(`${registry.path}/`))) {
    errors.push('LLM Evals module paths must be unique children of the overview path')
  }
  const { overview, modules } = splitLlmEvals(
    llmEvalsMarkdown,
    registry.modules.map(({ id, title }) => `# LLM Evals Module ${id} — ${title}`),
    registry.appendixHeading,
  )
  if (headingsOutsideFences(overview, chapterHeading).length !== 0) {
    errors.push('Numbered LLM Evals chapters belong in module pages, not the overview or appendix')
  }

  for (const [index, mod] of registry.modules.entries()) {
    const chapters = sectionsOutsideFences(modules[index], /^#{1,2} /).filter(({ heading }) => chapterHeading.test(heading))
    const expected = mod.chapters.map((title, offset) => `## ${mod.firstChapter + offset}. ${title}`)
    if (JSON.stringify(chapters.map(({ heading }) => heading)) !== JSON.stringify(expected)) {
      errors.push(`Module ${mod.id} chapter headings do not match the navigation registry`)
    }

    for (const chapter of chapters) {
      const number = chapterHeading.exec(chapter.heading)[1]
      const sections = sectionsOutsideFences(chapter.markdown, /^### /)
      const sectionNames = sections.map(({ heading }) => heading.slice(4).trimEnd())
      for (const heading of required) {
        if (sectionNames.filter((name) => name === heading).length !== 1) {
          errors.push(`Chapter ${number} must contain exactly one ### ${heading}`)
        }
      }

      const fences = [...scanMarkdown(chapter.markdown)].filter(
        (entry) => entry.type === 'fence' && entry.body.trim(),
      )
      if (!fences.some(({ info }) => info.split(/\s+/, 1)[0] === 'mermaid')) {
        errors.push(`Chapter ${number} missing a Mermaid diagram`)
      }
      if (!fences.some(({ info }) => /^(?:python|sql|bash|sh|shell|powershell|console)(?:\s|$)/.test(info))) {
        errors.push(`Chapter ${number} missing a code example`)
      }
      const exercise = sections.find(({ heading }) => heading.trimEnd() === '### Exercises')
      if (!exercise?.markdown.split('\n').slice(1).join('\n').trim()) {
        errors.push(`Chapter ${number} missing exercise content`)
      }
    }
  }
} catch (error) {
  errors.push(error.message)
}

if (errors.length) {
  console.error(errors.join('\n'))
  process.exitCode = 1
} else {
  console.log('LLM Evals documentation checks passed (6 modules, chapters 85–112).')
}
