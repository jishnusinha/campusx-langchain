export const LANGGRAPH_MARKER = '<!-- LANGGRAPH_CURRICULUM_START -->'
export const LANGSMITH_MARKER = '<!-- LANGSMITH_CURRICULUM_START -->'
export const LLM_EVALS_MARKER = '<!-- LLM_EVALS_CURRICULUM_START -->'

export function openingFence(line) {
  const match = /^ {0,3}(`{3,}|~{3,})(.*)$/.exec(line)
  if (!match || (match[1][0] === '`' && match[2].includes('`'))) return null
  return { marker: match[1], info: match[2].trim() }
}

export function closesFence(line, fence) {
  const match = /^ {0,3}(`{3,}|~{3,})[ \t]*$/.exec(line)
  return Boolean(match && match[1][0] === fence.marker[0] && match[1].length >= fence.marker.length)
}

// Keep source offsets unchanged even when the file uses CRLF line endings.
export function* scanMarkdown(source) {
  let fence = null
  let start = 0
  for (const rawLine of source.split('\n')) {
    const text = rawLine.replace(/\r$/, '')
    const end = start + rawLine.length
    if (fence) {
      if (closesFence(text, fence)) {
        yield { type: 'fence', info: fence.info, body: source.slice(fence.bodyStart, start), start: fence.start, end }
        fence = null
      }
    } else {
      const opening = openingFence(text)
      if (opening) fence = { ...opening, start, bodyStart: end + 1 }
      else yield { type: 'line', text, start, end: start + text.length }
    }
    start = end + 1
  }
}

export function splitCurriculum(source) {
  const markers = [LANGGRAPH_MARKER, LANGSMITH_MARKER, LLM_EVALS_MARKER]
  const positions = new Map()
  for (const line of scanMarkdown(source)) {
    if (line.type !== 'line') continue
    const marker = line.text.trim()
    if (!markers.includes(marker)) continue
    if (positions.has(marker)) throw new Error(`${marker} must appear once`)
    positions.set(marker, line)
  }
  const [langgraph, langsmith, llmEvals] = markers.map((marker) => {
    const position = positions.get(marker)
    if (!position) throw new Error(`Missing curriculum marker ${marker}`)
    return position
  })
  if (!(langgraph.start < langsmith.start && langsmith.start < llmEvals.start)) {
    throw new Error('Curriculum markers must appear in order: LangGraph, then LangSmith, then LLM Evals')
  }
  return {
    ragMarkdown: source.slice(0, langgraph.start),
    langgraphMarkdown: source.slice(langgraph.end, langsmith.start),
    langsmithMarkdown: source.slice(langsmith.end, llmEvals.start),
    llmEvalsMarkdown: source.slice(llmEvals.end),
  }
}

export function splitLlmEvals(source, moduleHeadings, appendixHeading) {
  const expected = [...moduleHeadings, appendixHeading]
  const boundaries = [...scanMarkdown(source)].filter(
    (entry) => entry.type === 'line' &&
      (/^# LLM Evals Module\b/.test(entry.text) || entry.text === appendixHeading),
  )
  if (boundaries.length !== expected.length || boundaries.some(({ text }, index) => text !== expected[index])) {
    throw new Error(`Unexpected LLM Evals module or appendix headings: ${boundaries.map(({ text }) => text).join(', ') || 'none'}`)
  }
  const appendixStart = boundaries.at(-1).start
  return {
    overview: `${source.slice(0, boundaries[0].start).trim()}\n\n${source.slice(appendixStart).trim()}`,
    modules: boundaries.slice(0, -1).map(({ start }, index) => source.slice(start, boundaries[index + 1].start).trimEnd()),
  }
}
