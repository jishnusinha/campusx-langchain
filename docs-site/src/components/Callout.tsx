import type { ReactNode } from 'react'

type Props = {
  type?: 'tip' | 'warn' | 'info'
  title?: string
  children: ReactNode
}

const labels = {
  tip: 'Tip',
  warn: 'Watch out',
  info: 'Good to know',
}

export function Callout({ type = 'info', title, children }: Props) {
  return (
    <aside className={`callout ${type}`}>
      <div className="callout-title">{title ?? labels[type]}</div>
      {children}
    </aside>
  )
}
