import type { ReactNode } from 'react'

export type CalloutType =
  | 'tip'
  | 'warn'
  | 'info'
  | 'concept'
  | 'note'
  | 'mistake'
  | 'practice'
  | 'interview'
  | 'exercise'

type Props = {
  type?: CalloutType
  title?: string
  children: ReactNode
}

const labels: Record<CalloutType, string> = {
  tip: 'Key concept',
  concept: 'Key concept',
  warn: 'Common mistake',
  mistake: 'Common mistake',
  info: 'Important note',
  note: 'Important note',
  practice: 'Industry practice',
  interview: 'Interview tip',
  exercise: 'Exercise',
}

function Icon({ type }: { type: CalloutType }) {
  const stroke = 'currentColor'
  if (type === 'warn' || type === 'mistake') {
    return (
      <svg className="callout-icon" viewBox="0 0 16 16" aria-hidden="true">
        <path d="M8 2.2 14.2 13H1.8L8 2.2Z" fill="none" stroke={stroke} strokeWidth="1.3" />
        <path d="M8 6.2v3.2M8 11.2h.01" stroke={stroke} strokeWidth="1.3" strokeLinecap="round" />
      </svg>
    )
  }
  if (type === 'practice') {
    return (
      <svg className="callout-icon" viewBox="0 0 16 16" aria-hidden="true">
        <path d="M3 8.2 6.3 11.4 13 4.6" fill="none" stroke={stroke} strokeWidth="1.4" strokeLinecap="round" />
      </svg>
    )
  }
  if (type === 'exercise') {
    return (
      <svg className="callout-icon" viewBox="0 0 16 16" aria-hidden="true">
        <rect x="3" y="2.5" width="10" height="11" rx="1.4" fill="none" stroke={stroke} strokeWidth="1.3" />
        <path d="M5.4 6h5.2M5.4 8.4h5.2M5.4 10.8h3.2" stroke={stroke} strokeWidth="1.2" strokeLinecap="round" />
      </svg>
    )
  }
  return (
    <svg className="callout-icon" viewBox="0 0 16 16" aria-hidden="true">
      <circle cx="8" cy="8" r="5.4" fill="none" stroke={stroke} strokeWidth="1.3" />
      <path d="M8 7.1v3.4M8 5.2h.01" stroke={stroke} strokeWidth="1.3" strokeLinecap="round" />
    </svg>
  )
}

export function Callout({ type = 'info', title, children }: Props) {
  const resolved = title ? inferType(type, title) : type
  return (
    <aside className={`callout ${resolved}`}>
      <div className="callout-title">
        <Icon type={resolved} />
        <span>{title ?? labels[resolved]}</span>
      </div>
      {children}
    </aside>
  )
}

function inferType(type: CalloutType, title: string): CalloutType {
  const value = title.toLowerCase()
  if (value.includes('exercise')) return 'exercise'
  if (value.includes('interview')) return 'interview'
  if (value.includes('industry')) return 'practice'
  if (value.includes('mistake') || value.includes('gotcha') || value.includes('watch out')) return 'mistake'
  return type
}
