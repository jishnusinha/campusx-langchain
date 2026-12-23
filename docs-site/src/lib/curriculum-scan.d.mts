export const LANGGRAPH_MARKER: string
export const LANGSMITH_MARKER: string
export const LLM_EVALS_MARKER: string

type Fence = { marker: string; info: string }
type SourceRange = { start: number; end: number }
type ScannedLine = SourceRange & { type: 'line'; text: string }
type ScannedFence = SourceRange & { type: 'fence'; info: string; body: string }

export function openingFence(line: string): Fence | null
export function closesFence(line: string, fence: Fence): boolean
export function scanMarkdown(source: string): IterableIterator<ScannedLine | ScannedFence>
export function splitCurriculum(source: string): {
  ragMarkdown: string
  langgraphMarkdown: string
  langsmithMarkdown: string
  llmEvalsMarkdown: string
}

export function splitLlmEvals(source: string, moduleHeadings: string[], appendixHeading: string): {
  overview: string
  modules: string[]
}
