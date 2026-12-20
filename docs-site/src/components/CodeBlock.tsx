import { useMemo, useState, type ReactNode } from 'react'

type Props = {
  code: string
  language?: string
  title?: string
}

const KEYWORDS = new Set([
  'from', 'import', 'as', 'def', 'class', 'return', 'if', 'elif', 'else', 'for', 'in',
  'while', 'with', 'try', 'except', 'raise', 'True', 'False', 'None', 'and', 'or', 'not',
  'async', 'await', 'yield', 'lambda', 'pass', 'break', 'continue',
])

function highlightPython(code: string) {
  const lines = code.replace(/\t/g, '  ').split('\n')
  return lines.map((line, lineIdx) => {
    if (line.trim().startsWith('#')) {
      return (
        <span key={lineIdx} className="tok-com">
          {line}
          {'\n'}
        </span>
      )
    }

    const parts: ReactNode[] = []
    const regex =
      /("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|#.*|\b\d+\.?\d*\b|\b[A-Za-z_][A-Za-z0-9_]*\b|\s+|.)/g
    let match: RegExpExecArray | null
    let key = 0
    while ((match = regex.exec(line)) !== null) {
      const token = match[0]
      if (token.startsWith('#')) {
        parts.push(
          <span key={key++} className="tok-com">
            {token}
          </span>,
        )
      } else if (token.startsWith('"') || token.startsWith("'")) {
        parts.push(
          <span key={key++} className="tok-str">
            {token}
          </span>,
        )
      } else if (/^\d/.test(token)) {
        parts.push(
          <span key={key++} className="tok-num">
            {token}
          </span>,
        )
      } else if (/^[A-Za-z_]/.test(token)) {
        const next = line.slice(regex.lastIndex).match(/^\s*\(/)
        if (KEYWORDS.has(token)) {
          parts.push(
            <span key={key++} className="tok-kw">
              {token}
            </span>,
          )
        } else if (/^[A-Z]/.test(token)) {
          parts.push(
            <span key={key++} className="tok-cls">
              {token}
            </span>,
          )
        } else if (next) {
          parts.push(
            <span key={key++} className="tok-fn">
              {token}
            </span>,
          )
        } else {
          parts.push(<span key={key++}>{token}</span>)
        }
      } else {
        parts.push(<span key={key++}>{token}</span>)
      }
    }
    parts.push('\n')
    return <span key={lineIdx}>{parts}</span>
  })
}

function highlightBash(code: string) {
  return code.split('\n').map((line, lineIdx) => {
    if (line.trim().startsWith('#')) {
      return (
        <span key={lineIdx} className="tok-com">
          {line}
          {'\n'}
        </span>
      )
    }
    return (
      <span key={lineIdx}>
        {line}
        {'\n'}
      </span>
    )
  })
}

export function CodeBlock({ code, language = 'python', title }: Props) {
  const [copied, setCopied] = useState(false)
  const highlighted = useMemo(() => {
    const trimmed = code.trim()
    if (language === 'python') return highlightPython(trimmed)
    if (language === 'bash' || language === 'shell') return highlightBash(trimmed)
    return `${trimmed}\n`
  }, [code, language])

  async function copy() {
    try {
      await navigator.clipboard.writeText(code.trim())
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1400)
    } catch {
      setCopied(false)
    }
  }

  return (
    <div className="code-block">
      <div className="code-header">
        <span>{title ?? language}</span>
        <button type="button" onClick={copy}>
          {copied ? 'Copied' : 'Copy'}
        </button>
      </div>
      <pre>
        <code>{highlighted}</code>
      </pre>
    </div>
  )
}
