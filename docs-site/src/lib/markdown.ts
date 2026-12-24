import { closesFence, openingFence } from './curriculum-scan.mjs'

export type Block =
  | { type: 'h1'; text: string; id: string }
  | { type: 'h2'; text: string; id: string }
  | { type: 'h3'; text: string; id: string }
  | { type: 'h4'; text: string; id: string }
  | { type: 'p'; text: string }
  | { type: 'ul'; items: string[] }
  | { type: 'ol'; items: string[] }
  | { type: 'table'; headers: string[]; rows: string[][] }
  | { type: 'code'; language: string; code: string; title?: string; classification?: string }
  | { type: 'mermaid'; chart: string }
  | { type: 'quote'; text: string }
  | { type: 'hr' }
  | { type: 'check'; items: { checked: boolean; text: string }[] }

export function slugify(text: string) {
  const chapter = text.match(/^(\d+)\.\s+/)
  if (chapter) return `ch-${chapter[1]}`
  return text
    .toLowerCase()
    .replace(/[`*_]/g, '')
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-|-$/g, '')
}

function splitTableRow(line: string) {
  return line
    .trim()
    .replace(/^\|/, '')
    .replace(/\|$/, '')
    .split('|')
    .map((cell) => cell.trim())
}

function isTableSep(line: string) {
  return /^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?$/.test(line.trim())
}

export function parseMarkdown(source: string): Block[] {
  const lines = source.replace(/\r\n/g, '\n').split('\n')
  const blocks: Block[] = []
  let i = 0

  while (i < lines.length) {
    const line = lines[i]
    const trimmed = line.trim()

    if (!trimmed) {
      i += 1
      continue
    }

    if (trimmed === '---') {
      blocks.push({ type: 'hr' })
      i += 1
      continue
    }

    const fence = openingFence(line)
    if (fence) {
      const language = fence.info.split(/\s+/, 1)[0] || 'text'
      const title = fence.info.match(/title="([^"]*)"/)?.[1]
      const classification = fence.info.match(/class="([^"]*)"/)?.[1]
      const body: string[] = []
      i += 1
      while (i < lines.length && !closesFence(lines[i], fence)) {
        body.push(lines[i])
        i += 1
      }
      i += 1
      const code = body.join('\n')
      if (language === 'mermaid') blocks.push({ type: 'mermaid', chart: code })
      else blocks.push({ type: 'code', language, code, title, classification })
      continue
    }

    if (trimmed.startsWith('# ')) {
      const text = trimmed.slice(2)
      blocks.push({ type: 'h1', text, id: slugify(text) })
      i += 1
      continue
    }
    if (trimmed.startsWith('## ')) {
      const text = trimmed.slice(3)
      blocks.push({ type: 'h2', text, id: slugify(text) })
      i += 1
      continue
    }
    if (trimmed.startsWith('#### ')) {
      const text = trimmed.slice(5)
      blocks.push({ type: 'h4', text, id: slugify(text) })
      i += 1
      continue
    }
    if (trimmed.startsWith('### ')) {
      const text = trimmed.slice(4)
      blocks.push({ type: 'h3', text, id: slugify(text) })
      i += 1
      continue
    }

    if (trimmed.startsWith('>')) {
      const quote: string[] = []
      while (i < lines.length && lines[i].trim().startsWith('>')) {
        quote.push(lines[i].replace(/^\s*>\s?/, ''))
        i += 1
      }
      blocks.push({ type: 'quote', text: quote.join('\n').trim() })
      continue
    }

    if (trimmed.startsWith('|') && i + 1 < lines.length && isTableSep(lines[i + 1])) {
      const headers = splitTableRow(trimmed)
      i += 2
      const rows: string[][] = []
      while (i < lines.length && lines[i].trim().startsWith('|')) {
        rows.push(splitTableRow(lines[i]))
        i += 1
      }
      blocks.push({ type: 'table', headers, rows })
      continue
    }

    if (/^- \[.\] /.test(trimmed)) {
      const items: { checked: boolean; text: string }[] = []
      while (i < lines.length && /^- \[.\] /.test(lines[i].trim())) {
        const item = lines[i].trim()
        items.push({ checked: item.startsWith('- [x] ') || item.startsWith('- [X] '), text: item.slice(6) })
        i += 1
      }
      blocks.push({ type: 'check', items })
      continue
    }

    if (trimmed.startsWith('- ')) {
      const items: string[] = []
      while (i < lines.length && lines[i].trim().startsWith('- ')) {
        items.push(lines[i].trim().slice(2))
        i += 1
      }
      blocks.push({ type: 'ul', items })
      continue
    }

    if (/^\d+\.\s/.test(trimmed)) {
      const items: string[] = []
      while (i < lines.length && /^\d+\.\s/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^\d+\.\s/, ''))
        i += 1
      }
      blocks.push({ type: 'ol', items })
      continue
    }

    const para: string[] = [trimmed]
    i += 1
    while (
      i < lines.length &&
      lines[i].trim() &&
      !lines[i].trim().startsWith('#') &&
      !openingFence(lines[i]) &&
      !lines[i].trim().startsWith('|') &&
      !lines[i].trim().startsWith('- ') &&
      !lines[i].trim().startsWith('>') &&
      !/^\d+\.\s/.test(lines[i].trim()) &&
      lines[i].trim() !== '---'
    ) {
      para.push(lines[i].trim())
      i += 1
    }
    blocks.push({ type: 'p', text: para.join(' ') })
  }

  return blocks
}
