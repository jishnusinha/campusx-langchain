import { useEffect, useId, useState } from 'react'

type Props = {
  chart: string
  caption?: string
}

let mermaidReady: Promise<typeof import('mermaid')> | null = null

function loadMermaid() {
  if (!mermaidReady) {
    mermaidReady = import('mermaid').then((mod) => {
      mod.default.initialize({
        startOnLoad: false,
        securityLevel: 'strict',
        theme: 'base',
        themeVariables: {
          primaryColor: '#e7f6f3',
          primaryTextColor: '#0a1628',
          primaryBorderColor: '#0f766e',
          lineColor: '#5a6a7e',
          secondaryColor: '#f3e0d4',
          tertiaryColor: '#ffffff',
          fontFamily: 'Figtree, system-ui, sans-serif',
        },
      })
      return mod
    })
  }
  return mermaidReady
}

export function MermaidDiagram({ chart, caption }: Props) {
  const reactId = useId().replace(/:/g, '')
  const [svg, setSvg] = useState('')
  const [error, setError] = useState<string | null>(null)
  const label = caption ?? 'Architecture diagram'

  useEffect(() => {
    let cancelled = false
    const id = `mermaid-${reactId}-${Math.random().toString(36).slice(2, 8)}`

    loadMermaid()
      .then(async (mod) => {
        const rendered = await mod.default.render(id, chart.trim())
        if (!cancelled) {
          setSvg(rendered.svg)
          setError(null)
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setSvg('')
          setError(err instanceof Error ? err.message : 'Could not render diagram')
        }
      })

    return () => {
      cancelled = true
    }
  }, [chart, reactId])

  return (
    <figure className="diagram mermaid-figure" aria-label={label}>
      {svg ? (
        <div
          className="mermaid-svg"
          role="img"
          aria-label={label}
          dangerouslySetInnerHTML={{ __html: svg }}
        />
      ) : error ? (
        <pre className="mermaid-fallback">{chart.trim()}</pre>
      ) : (
        <div className="mermaid-loading">Rendering diagram…</div>
      )}
      <figcaption className="diagram-caption">{label}</figcaption>
    </figure>
  )
}
