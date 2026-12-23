import type { ReactNode } from 'react'

type Node = {
  label: string
  tone?: 'default' | 'accent' | 'warm' | 'ink'
}

type Props = {
  nodes: Node[]
  caption?: string
}

export function FlowDiagram({ nodes, caption }: Props) {
  return (
    <figure className="diagram" aria-label={caption ?? 'Workflow diagram'}>
      <div className="flow">
        {nodes.map((node, index) => (
          <div key={`${node.label}-${index}`} style={{ display: 'contents' }}>
            {index > 0 && <span className="flow-arrow">→</span>}
            <div className={`flow-node ${node.tone ?? 'default'}`}>{node.label}</div>
          </div>
        ))}
      </div>
      {caption ? <figcaption className="diagram-caption">{caption}</figcaption> : null}
    </figure>
  )
}

export function DiagramFrame({ children, caption }: { children: ReactNode; caption?: string }) {
  return (
    <figure className="diagram">
      {children}
      {caption ? <figcaption className="diagram-caption">{caption}</figcaption> : null}
    </figure>
  )
}
