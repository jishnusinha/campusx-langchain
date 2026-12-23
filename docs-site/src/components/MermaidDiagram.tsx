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
          primaryColor: '#FFF3D4',
          primaryTextColor: '#2E2822',
          primaryBorderColor: '#9B452C',
          lineColor: '#6A5D4B',
          secondaryColor: '#F3DDC7',
          tertiaryColor: '#FFFCF2',
          background: '#FFFCF2',
          mainBkg: '#FFF3D4',
          nodeBorder: '#9B452C',
          clusterBkg: '#F5F0D6',
          clusterBorder: '#8C7B5B',
          titleColor: '#2E2822',
          edgeLabelBackground: '#FFFCF2',
          actorBkg: '#FFF3D4',
          actorBorder: '#9B452C',
          actorTextColor: '#2E2822',
          actorLineColor: '#6A5D4B',
          signalColor: '#6A5D4B',
          signalTextColor: '#2E2822',
          labelBoxBkgColor: '#F3DDC7',
          labelBoxBorderColor: '#9B452C',
          labelTextColor: '#2E2822',
          noteBkgColor: '#F7E8BF',
          noteTextColor: '#2E2822',
          noteBorderColor: '#8C7B5B',
          activationBkgColor: '#F3DDC7',
          sequenceNumberColor: '#FFFCF2',
          fontFamily: 'Figtree, system-ui, sans-serif',
          fontSize: '14px',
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
