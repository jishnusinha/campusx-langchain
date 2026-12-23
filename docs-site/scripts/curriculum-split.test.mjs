import assert from 'node:assert/strict'
import { test } from 'node:test'
import { scanMarkdown, splitLlmEvals } from '../src/lib/curriculum-scan.mjs'
import { headingsOutsideFences, LLM_EVALS_MARKER, LANGGRAPH_MARKER, LANGSMITH_MARKER, splitCurriculum } from './curriculum-split.mjs'

const markers = [LANGGRAPH_MARKER, LANGSMITH_MARKER, LLM_EVALS_MARKER]

for (const newline of ['\n', '\r\n']) {
  test(`splits all four curricula with ${JSON.stringify(newline)} untouched`, () => {
    const source = ['RAG', `  ${LANGGRAPH_MARKER} `, 'Graph', LANGSMITH_MARKER, 'Smith', LLM_EVALS_MARKER, 'Evals'].join(newline)
    assert.deepEqual(splitCurriculum(source), {
      ragMarkdown: `RAG${newline}`,
      langgraphMarkdown: `${newline}Graph${newline}`,
      langsmithMarkdown: `${newline}Smith${newline}`,
      llmEvalsMarkdown: `${newline}Evals`,
    })
  })
}

for (const marker of markers) {
  test(`rejects a missing or inline ${marker}`, () => {
    const others = markers.filter((other) => other !== marker)
    assert.throws(() => splitCurriculum(others.join('\n')), /Missing curriculum marker/)
    assert.throws(() => splitCurriculum([...others, `Example: ${marker}`].join('\n')), /Missing curriculum marker/)
  })

  test(`rejects a duplicate ${marker}`, () => {
    assert.throws(() => splitCurriculum([...markers, marker].join('\n')), /must appear once/)
  })
}

test('rejects out-of-order markers', () => {
  assert.throws(() => splitCurriculum([LANGGRAPH_MARKER, LLM_EVALS_MARKER, LANGSMITH_MARKER].join('\n')), /must appear in order/)
})

test('ignores faux markers inside matching fences, including false closers', () => {
  const example = [
    '   ````markdown',
    '~~~',
    '```',
    '````python',
    ...markers,
    '    ````',
    ...markers,
    '   `````  ',
    ' ~~~ example',
    '```',
    '~~',
    '~~~ not a closer',
    ...markers,
    ' ~~~',
  ].join('\r\n')
  const source = [example, ...markers].join('\r\n')
  assert.equal(splitCurriculum(source).ragMarkdown, `${example}\r\n`)
  assert.throws(() => splitCurriculum([example, ...markers.slice(0, -1)].join('\r\n')), /Missing curriculum marker.*LLM_EVALS/)
})

test('an unclosed fence cannot supply a missing marker', () => {
  assert.throws(
    () => splitCurriculum([LANGGRAPH_MARKER, LANGSMITH_MARKER, '~~~', LLM_EVALS_MARKER].join('\n')),
    /Missing curriculum marker.*LLM_EVALS/,
  )
})

test('finds only visible headings and extracts CRLF Mermaid fences', () => {
  const markdown = ['## 85. Actual heading', ' ````mermaid', 'graph TD', '```', '## 86. Inside code', ' ````', '## 87. Another heading'].join('\r\n')
  assert.deepEqual(headingsOutsideFences(markdown, /^## \d+\. /g), ['## 85. Actual heading', '## 87. Another heading'])
  const [chart] = [...scanMarkdown(markdown)].filter(({ type }) => type === 'fence')
  assert.equal(chart.info, 'mermaid')
  assert.equal(chart.body, 'graph TD\r\n```\r\n## 86. Inside code\r\n')
})

test('keeps fenced module and appendix examples outside boundary matching', () => {
  const heading = '# LLM Evals Module V — Evaluation foundations'
  const appendix = '## LLM Evals interview revision matrix'
  const markdown = ['# Introduction', '~~~md', heading, appendix, '~~~', heading, '## 85. Chapter', appendix, 'Revision'].join('\r\n')
  const slices = splitLlmEvals(markdown, [heading], appendix)
  assert.equal(slices.modules[0], `${heading}\r\n## 85. Chapter`)
  assert.equal(slices.overview.endsWith(`${appendix}\r\nRevision`), true)
  assert.throws(() => splitLlmEvals(`${markdown}\n${appendix}`, [heading], appendix), /Unexpected LLM Evals/)
})
