import { curriculum } from './curriculum'
import { splitLlmEvals } from './curriculum-scan.mjs'
import registry from './llmEvalsModules.json'
import { parseMarkdown } from './markdown'

export const llmEvalsPath = registry.path
export const llmEvalsTitle = registry.title
export const llmEvalsDescription = 'Build datasets, grade model and application outputs, and turn evaluation results into release decisions.'

export const llmEvalsModules = registry.modules.map((mod) => {
  const lastChapter = mod.firstChapter + mod.chapters.length - 1
  const title = `Module ${mod.id} — ${mod.title}`
  return {
    ...mod,
    title,
    heading: `# LLM Evals ${title}`,
    kicker: `Chapters ${mod.firstChapter}–${lastChapter}`,
    chapters: mod.chapters.map((label, index) => {
      const number = mod.firstChapter + index
      return { id: `ch-${number}`, label: `${number}. ${label}` }
    }),
  }
})

export const llmEvalsChapterCount = llmEvalsModules.reduce((count, mod) => count + mod.chapters.length, 0)

let slices: ReturnType<typeof splitLlmEvals> | undefined

function getSlices() {
  return slices ??= splitLlmEvals(
    curriculum.llmEvalsMarkdown,
    llmEvalsModules.map((mod) => mod.heading),
    registry.appendixHeading,
  )
}

export function getLlmEvalsOverview() {
  const markdown = getSlices().overview
  const toc = parseMarkdown(markdown).flatMap((block) =>
    block.type === 'h2' ? [{ id: block.id, label: block.text }] : [],
  )
  return { markdown, toc }
}

export function getLlmEvalsModuleMarkdown(moduleId: string) {
  const index = llmEvalsModules.findIndex((mod) => mod.id === moduleId)
  if (index < 0) throw new Error(`Unknown LLM Evals module ${moduleId}`)
  return getSlices().modules[index]
}
