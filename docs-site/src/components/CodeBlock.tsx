import { useMemo, useState, type ReactNode } from 'react'

type Props = {
  code: string
  language?: string
  title?: string
  classification?: string
}

const KEYWORDS = new Set([
  'from', 'import', 'as', 'def', 'class', 'return', 'if', 'elif', 'else', 'for', 'in',
  'while', 'with', 'try', 'except', 'raise', 'True', 'False', 'None', 'and', 'or', 'not',
  'async', 'await', 'yield', 'lambda', 'pass', 'break', 'continue',
])

function highlightPythonLine(line: string) {
  if (line.trim().startsWith('#')) {
    return <span className="tok-com">{line}</span>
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
  return parts
}

function highlightLine(line: string, language: string) {
  if (language === 'python') return highlightPythonLine(line)
  if ((language === 'bash' || language === 'shell') && line.trim().startsWith('#')) {
    return <span className="tok-com">{line}</span>
  }
  return line
}

export function CodeBlock({ code, language = 'python', title, classification }: Props) {
  const [copied, setCopied] = useState(false)
  const source = code.replace(/\n$/, '')
  const lines = useMemo(() => source.split('\n'), [source])
  const showLines = lines.length > 1

  function copyWithFallback() {
    const area = document.createElement('textarea')
    area.value = source
    area.setAttribute('readonly', '')
    area.style.position = 'fixed'
    area.style.left = '-9999px'
    document.body.appendChild(area)
    area.select()
    const ok = document.execCommand('copy')
    document.body.removeChild(area)
    if (!ok) throw new Error('copy failed')
  }

  async function copy() {
    try {
      if (navigator.clipboard?.writeText) {
        try {
          await navigator.clipboard.writeText(source)
        } catch {
          copyWithFallback()
        }
      } else {
        copyWithFallback()
      }
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1600)
    } catch {
      setCopied(false)
    }
  }

  return (
    <div className={`code-block${showLines ? '' : ' no-lines'}`}>
      <div className="code-header">
        <div className="code-header-meta">
          <span className="code-title">{title ?? language}</span>
          {classification ? <span className="code-class">{classification}</span> : null}
          <span className="code-lang">{language}</span>
        </div>
        <button
          type="button"
          className={copied ? 'copied' : undefined}
          onClick={copy}
          aria-label={copied ? 'Code copied' : 'Copy code'}
        >
          {copied ? 'Copied' : 'Copy'}
        </button>
      </div>
      <pre>
        <code>
          {lines.map((line, index) => (
            <span className="code-line" key={index}>
              {showLines ? (
                <span className="code-ln" aria-hidden="true">
                  {index + 1}
                </span>
              ) : null}
              <span className="code-lc">{highlightLine(line, language)}</span>
            </span>
          ))}
        </code>
      </pre>
      <span className="visually-hidden" aria-live="polite">
        {copied ? 'Copied to clipboard' : ''}
      </span>
    </div>
  )
}
