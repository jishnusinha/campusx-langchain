import raw from '../content/advanced-rag.md?raw'

export const LANGGRAPH_MARKER = '<!-- LANGGRAPH_CURRICULUM_START -->'

function markerIndex(source: string) {
  const lines = source.split('\n')
  let offset = 0
  let inFence = false
  let found = -1
  for (const line of lines) {
    if (line.startsWith('```')) inFence = !inFence
    if (!inFence && line.trim() === LANGGRAPH_MARKER) {
      if (found >= 0) throw new Error('LangGraph curriculum marker must appear once')
      found = offset
    }
    offset += line.length + 1
  }
  if (found < 0) throw new Error('Missing LangGraph curriculum marker')
  return found
}

export function splitCurriculum(source = raw) {
  const index = markerIndex(source)
  return {
    ragMarkdown: source.slice(0, index).trimEnd() + '\n',
    langgraphMarkdown: source.slice(index + LANGGRAPH_MARKER.length).trim() + '\n',
    fullMarkdown: source,
  }
}

export const curriculum = splitCurriculum()
