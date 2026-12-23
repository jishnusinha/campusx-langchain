import raw from '../content/advanced-rag.md?raw'

export const LANGGRAPH_MARKER = '<!-- LANGGRAPH_CURRICULUM_START -->'
export const LANGSMITH_MARKER = '<!-- LANGSMITH_CURRICULUM_START -->'

function markerIndex(source: string, marker: string) {
  const lines = source.split('\n')
  let offset = 0
  let inFence = false
  let found = -1
  for (const line of lines) {
    if (line.startsWith('```') || line.startsWith('~~~')) inFence = !inFence
    if (!inFence && line.trim() === marker) {
      if (found >= 0) throw new Error(`${marker} must appear once`)
      found = offset
    }
    offset += line.length + 1
  }
  if (found < 0) throw new Error(`Missing curriculum marker ${marker}`)
  return found
}

export function splitCurriculum(source = raw) {
  const langgraphAt = markerIndex(source, LANGGRAPH_MARKER)
  const langsmithAt = markerIndex(source, LANGSMITH_MARKER)
  if (!(langgraphAt < langsmithAt)) {
    throw new Error('Curriculum markers must appear in order: LangGraph, then LangSmith')
  }
  return {
    ragMarkdown: source.slice(0, langgraphAt).trimEnd() + '\n',
    langgraphMarkdown: source.slice(langgraphAt + LANGGRAPH_MARKER.length, langsmithAt).trim() + '\n',
    langsmithMarkdown: source.slice(langsmithAt + LANGSMITH_MARKER.length).trim() + '\n',
    fullMarkdown: source,
  }
}

export const curriculum = splitCurriculum()
