export const LANGGRAPH_MARKER = '<!-- LANGGRAPH_CURRICULUM_START -->'
export const LANGSMITH_MARKER = '<!-- LANGSMITH_CURRICULUM_START -->'

function findMarker(source, marker) {
  const lines = source.split('\n')
  let inFence = false
  let found = -1
  let offset = 0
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

export function splitCurriculum(source) {
  const langgraphAt = findMarker(source, LANGGRAPH_MARKER)
  const langsmithAt = findMarker(source, LANGSMITH_MARKER)
  if (!(langgraphAt < langsmithAt)) {
    throw new Error('Curriculum markers must appear in order: LangGraph, then LangSmith')
  }
  return {
    ragMarkdown: source.slice(0, langgraphAt),
    langgraphMarkdown: source.slice(langgraphAt + LANGGRAPH_MARKER.length, langsmithAt),
    langsmithMarkdown: source.slice(langsmithAt + LANGSMITH_MARKER.length),
  }
}

export function headingsOutsideFences(markdown, pattern) {
  const lines = markdown.split('\n')
  let inFence = false
  const hits = []
  for (const line of lines) {
    if (line.startsWith('```') || line.startsWith('~~~')) inFence = !inFence
    else if (!inFence && pattern.test(line)) hits.push(line)
  }
  return hits
}
