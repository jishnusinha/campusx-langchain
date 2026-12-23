import raw from '../content/advanced-rag.md?raw'
import { splitCurriculum as splitSource } from './curriculum-scan.mjs'

export { LANGGRAPH_MARKER, LANGSMITH_MARKER, LLM_EVALS_MARKER } from './curriculum-scan.mjs'

export function splitCurriculum(source = raw) {
  const { ragMarkdown, langgraphMarkdown, langsmithMarkdown, llmEvalsMarkdown } = splitSource(source)
  return {
    ragMarkdown: ragMarkdown.trimEnd() + '\n',
    langgraphMarkdown: langgraphMarkdown.trim() + '\n',
    langsmithMarkdown: langsmithMarkdown.trim() + '\n',
    llmEvalsMarkdown: llmEvalsMarkdown.trim() + '\n',
    fullMarkdown: source,
  }
}

export const curriculum = splitCurriculum()
