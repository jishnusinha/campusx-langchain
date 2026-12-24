import { Fragment, type ReactNode } from 'react'
import { Callout } from './Callout'
import { CodeBlock } from './CodeBlock'
import { MermaidDiagram } from './MermaidDiagram'
import { parseMarkdown, type Block } from '../lib/markdown'

function renderInline(text: string): ReactNode[] {
  const nodes: ReactNode[] = []
  const pattern = /(\*\*[^*]+\*\*|`[^`]+`|\[[^\]]+\]\([^)]+\)|\*[^*]+\*)/g
  let last = 0
  let key = 0
  let match: RegExpExecArray | null
  while ((match = pattern.exec(text)) !== null) {
    if (match.index > last) nodes.push(text.slice(last, match.index))
    const token = match[0]
    if (token.startsWith('**')) {
      nodes.push(<strong key={key++}>{token.slice(2, -2)}</strong>)
    } else if (token.startsWith('`')) {
      nodes.push(
        <code key={key++} className="inline-code">
          {token.slice(1, -1)}
        </code>,
      )
    } else if (token.startsWith('[')) {
      const link = token.match(/^\[([^\]]+)\]\(([^)]+)\)$/)
      if (link) {
        const href = link[2]
        const external = href.startsWith('http')
        const resolved =
          !external && href.startsWith('/')
            ? `${import.meta.env.BASE_URL.replace(/\/$/, '')}${href}`
            : href
        nodes.push(
          <a
            key={key++}
            href={resolved}
            {...(external ? { target: '_blank', rel: 'noreferrer' } : {})}
          >
            {link[1]}
          </a>,
        )
      } else {
        nodes.push(token)
      }
    } else if (token.startsWith('*')) {
      nodes.push(<em key={key++}>{token.slice(1, -1)}</em>)
    }
    last = match.index + token.length
  }
  if (last < text.length) nodes.push(text.slice(last))
  return nodes
}

function calloutFromParagraph(text: string) {
  if (text.startsWith('**Exercise:**')) {
    return { type: 'exercise' as const, title: 'Exercise', body: text.replace(/^\*\*Exercise:\*\*\s*/, '') }
  }
  if (text.startsWith('**Interview check:**')) {
    return {
      type: 'interview' as const,
      title: 'Interview check',
      body: text.replace(/^\*\*Interview check:\*\*\s*/, ''),
    }
  }
  if (text.startsWith('**Expected behavior:**') || text.startsWith('**Expected outcomes')) {
    return { type: 'note' as const, title: 'Expected outcome (not a measured result)', body: text }
  }
  if (text.includes('Illustrative') || text.includes('teaching approximation') || text.includes('Self-RAG-inspired')) {
    return { type: 'note' as const, title: 'Research vs educational adaptation', body: text }
  }
  return null
}

function renderBlock(block: Block, index: number, hideFirstH1: boolean, isFirstH1: boolean) {
  switch (block.type) {
    case 'h1':
      if (hideFirstH1 && isFirstH1) return null
      return (
        <h1 key={index} id={block.id} className="md-h1">
          {renderInline(block.text)}
        </h1>
      )
    case 'h2':
      return (
        <h2 key={index} id={block.id} className="md-h2">
          {renderInline(block.text)}
        </h2>
      )
    case 'h3':
      return (
        <h3 key={index} id={block.id} className="md-h3">
          {renderInline(block.text)}
        </h3>
      )
    case 'h4':
      return (
        <h4 key={index} id={block.id} className="md-h4">
          {renderInline(block.text)}
        </h4>
      )
    case 'p': {
      const callout = calloutFromParagraph(block.text)
      if (callout) {
        return (
          <Callout key={index} type={callout.type} title={callout.title}>
            <p>{renderInline(callout.body)}</p>
          </Callout>
        )
      }
      return (
        <p key={index} className="md-p">
          {renderInline(block.text)}
        </p>
      )
    }
    case 'ul':
      return (
        <ul key={index} className="md-list">
          {block.items.map((item, itemIndex) => (
            <li key={itemIndex}>{renderInline(item)}</li>
          ))}
        </ul>
      )
    case 'ol':
      return (
        <ol key={index} className="md-list">
          {block.items.map((item, itemIndex) => (
            <li key={itemIndex}>{renderInline(item)}</li>
          ))}
        </ol>
      )
    case 'check':
      return (
        <ul key={index} className="md-check">
          {block.items.map((item, itemIndex) => (
            <li key={itemIndex}>
              <span aria-hidden="true">{item.checked ? '☑' : '☐'}</span> {renderInline(item.text)}
            </li>
          ))}
        </ul>
      )
    case 'table':
      return (
        <div key={index} className="table-wrap">
          <table className="compare-table">
            <thead>
              <tr>
                {block.headers.map((header, headerIndex) => (
                  <th key={`${header}-${headerIndex}`}>{renderInline(header)}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {block.rows.map((row, rowIndex) => (
                <tr key={rowIndex}>
                  {row.map((cell, cellIndex) => (
                    <td key={cellIndex}>{renderInline(cell)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )
    case 'code':
      return (
        <CodeBlock
          key={index}
          code={block.code}
          language={block.language}
          title={block.title ?? block.language}
          classification={block.classification}
        />
      )
    case 'mermaid':
      return (
        <MermaidDiagram
          key={index}
          chart={block.chart}
          caption="Curriculum architecture diagram"
        />
      )
    case 'quote':
      return (
        <Callout key={index} type="note" title="How to use this curriculum">
          {block.text.split('\n').map((line, lineIndex) => (
            <p key={lineIndex}>{renderInline(line)}</p>
          ))}
        </Callout>
      )
    case 'hr':
      return <hr key={index} className="md-hr" />
    default:
      return null
  }
}

export function MarkdownRenderer({
  markdown,
  hideFirstH1 = false,
  afterChapter,
  scopeChapterHeadings = false,
}: {
  markdown: string
  hideFirstH1?: boolean
  afterChapter?: (chapterId: string) => ReactNode
  scopeChapterHeadings?: boolean
}) {
  const blocks = parseMarkdown(markdown)
  const firstH1 = blocks.findIndex((block) => block.type === 'h1')
  const content: ReactNode[] = []
  let chapterId: string | undefined
  const appendChapterEnd = () => {
    if (chapterId && afterChapter) {
      content.push(<Fragment key={`after-${chapterId}`}>{afterChapter(chapterId)}</Fragment>)
    }
  }
  for (const [index, block] of blocks.entries()) {
    const newChapter = block.type === 'h2' && /^ch-\d+$/.test(block.id)
    if (newChapter || block.type === 'h1') {
      appendChapterEnd()
      chapterId = newChapter ? block.id : undefined
    }
    const scoped = scopeChapterHeadings && chapterId && (block.type === 'h3' || block.type === 'h4')
      ? { ...block, id: `${chapterId}-${block.id}` }
      : block
    content.push(renderBlock(scoped, index, hideFirstH1, index === firstH1))
  }
  appendChapterEnd()
  return <div className="markdown-doc">{content}</div>
}
