export const LANGGRAPH_MARKER = '<!-- LANGGRAPH_CURRICULUM_START -->'

export function splitCurriculum(source) {
  const lines = source.split('\n')
  let inFence = false
  let found = -1
  let offset = 0
  for (const line of lines) {
    if (line.startsWith('```')) inFence = !inFence
    if (!inFence && line.trim() === LANGGRAPH_MARKER) {
      if (found >= 0) throw new Error('LangGraph curriculum marker must appear once')
      found = offset
    }
    offset += line.length + 1
  }
  if (found < 0) throw new Error('Missing LangGraph curriculum marker')
  return {
    ragMarkdown: source.slice(0, found),
    langgraphMarkdown: source.slice(found + LANGGRAPH_MARKER.length),
  }
}

export function headingsOutsideFences(markdown, pattern) {
  const lines = markdown.split('\n')
  let inFence = false
  const hits = []
  for (const line of lines) {
    if (line.startsWith('```')) inFence = !inFence
    else if (!inFence && pattern.test(line)) hits.push(line)
  }
  return hits
}
