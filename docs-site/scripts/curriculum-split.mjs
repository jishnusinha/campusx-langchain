import { scanMarkdown } from '../src/lib/curriculum-scan.mjs'
export { LANGGRAPH_MARKER, LANGSMITH_MARKER, LLM_EVALS_MARKER, splitCurriculum } from '../src/lib/curriculum-scan.mjs'

export function headingsOutsideFences(markdown, pattern) {
  const matcher = new RegExp(pattern.source, pattern.flags.replace(/[gy]/g, ''))
  return [...scanMarkdown(markdown)]
    .filter((entry) => entry.type === 'line' && matcher.test(entry.text))
    .map((entry) => entry.text)
}

export function sectionsOutsideFences(markdown, pattern) {
  const starts = [...scanMarkdown(markdown)]
    .filter((entry) => entry.type === 'line' && pattern.test(entry.text))
  return starts.map((entry, index) => ({
    heading: entry.text,
    markdown: markdown.slice(entry.start, starts[index + 1]?.start),
  }))
}
