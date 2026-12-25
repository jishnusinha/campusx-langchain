import { useEffect, useMemo } from 'react'
import { useLocation } from 'react-router-dom'
import { MarkdownRenderer } from '../../components/MarkdownRenderer'
import { closesFence, openingFence } from '../../lib/curriculum-scan.mjs'

type Segment =
  | { kind: 'markdown'; markdown: string; hideFirstH1: boolean }
  | { kind: 'disclosure'; summary: string; markdown: string; hideFirstH1: boolean }

function headingLevel(line: string) {
  const match = /^(#{1,4})\s+/.exec(line.trim())
  return match ? match[1].length : 0
}

function headingText(line: string) {
  return line.trim().replace(/^#{1,4}\s+/, '')
}

function isHintStart(line: string) {
  const trimmed = line.trim()
  return trimmed.startsWith('**Hint:**') || trimmed.startsWith('**Hints in order:**')
}

function isSolutionHeading(line: string) {
  const text = headingText(line).toLowerCase()
  return (
    headingLevel(line) > 0 &&
    (text.includes('practice solution') ||
      text.includes('capstone solution') ||
      text.includes('answer key') ||
      text.includes('compact python version'))
  )
}

function disclosureSummary(line: string) {
  if (line.trim().startsWith('**Hints in order:**')) return 'Show hints'
  if (line.trim().startsWith('**Hint:**')) return 'Show hint'
  return 'Show solution'
}

export function splitPythonRefresherMarkdown(source: string, hideFirstH1: boolean): Segment[] {
  const lines = source.replace(/\r\n/g, '\n').split('\n')
  const segments: Segment[] = []
  let buffer: string[] = []
  let first = true
  let fence: { marker: string; info: string } | null = null
  let index = 0

  const flushMarkdown = () => {
    const markdown = buffer.join('\n').trim()
    buffer = []
    if (!markdown) return
    segments.push({ kind: 'markdown', markdown, hideFirstH1: first && hideFirstH1 })
    first = false
  }

  while (index < lines.length) {
    const line = lines[index]
    if (fence) {
      buffer.push(line)
      if (closesFence(line, fence)) fence = null
      index += 1
      continue
    }

    const opening = openingFence(line)
    if (opening) {
      fence = opening
      buffer.push(line)
      index += 1
      continue
    }

    if (isHintStart(line) || isSolutionHeading(line)) {
      flushMarkdown()
      const startLevel = headingLevel(line)
      const collected = [line]
      index += 1
      if (isHintStart(line) && line.trim().startsWith('**Hint:**')) {
        while (index < lines.length && lines[index].trim() && headingLevel(lines[index]) === 0) {
          collected.push(lines[index])
          index += 1
        }
      } else if (isHintStart(line)) {
        while (index < lines.length) {
          const next = lines[index]
          if (!fence && headingLevel(next) > 0) break
          collected.push(next)
          const nextFence = openingFence(next)
          if (nextFence) fence = nextFence
          else if (fence && closesFence(next, fence)) fence = null
          index += 1
        }
      } else {
        while (index < lines.length) {
          const next = lines[index]
          const nextFence: { marker: string; info: string } | null = !fence ? openingFence(next) : null
          if (!fence && headingLevel(next) > 0 && headingLevel(next) <= startLevel) break
          collected.push(next)
          if (nextFence) fence = nextFence
          else if (fence && closesFence(next, fence)) fence = null
          index += 1
        }
      }
      segments.push({
        kind: 'disclosure',
        summary: disclosureSummary(line),
        markdown: collected.join('\n').trim(),
        hideFirstH1: false,
      })
      first = false
      continue
    }

    buffer.push(line)
    index += 1
  }

  flushMarkdown()
  return segments
}

export function PythonRefresherMarkdown({
  markdown,
  hideFirstH1 = false,
}: {
  markdown: string
  hideFirstH1?: boolean
}) {
  const location = useLocation()
  const segments = useMemo(
    () => splitPythonRefresherMarkdown(markdown, hideFirstH1),
    [markdown, hideFirstH1],
  )

  useEffect(() => {
    const id = decodeURIComponent(location.hash.replace(/^#/, ''))
    if (!id) return
    const target = document.getElementById(id)
    const disclosure = target?.closest('details')
    if (disclosure) disclosure.open = true
  }, [location.hash, segments])

  return (
    <div className="python-refresher-doc">
      {segments.map((segment, index) =>
        segment.kind === 'disclosure' ? (
          <details key={`${segment.summary}-${index}`} className="lesson-disclosure">
            <summary>{segment.summary}</summary>
            <MarkdownRenderer markdown={segment.markdown} hideFirstH1={segment.hideFirstH1} />
          </details>
        ) : (
          <MarkdownRenderer
            key={`md-${index}`}
            markdown={segment.markdown}
            hideFirstH1={segment.hideFirstH1}
          />
        ),
      )}
    </div>
  )
}
