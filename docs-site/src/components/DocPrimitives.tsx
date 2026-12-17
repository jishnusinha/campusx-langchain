import type { ReactNode } from 'react'
import { Link } from 'react-router-dom'
import { getNeighbors, type NavItem } from '../data/nav'

export function DocHero({
  kicker,
  title,
  subtitle,
  toc,
}: {
  kicker: string
  title: string
  subtitle: string
  toc?: { id: string; label: string }[]
}) {
  return (
    <header className="doc-hero">
      <div className="doc-kicker">{kicker}</div>
      <h1>{title}</h1>
      <p>{subtitle}</p>
      {toc && toc.length > 0 ? (
        <ul className="toc-inline">
          {toc.map((item) => (
            <li key={item.id}>
              <a href={`#${item.id}`}>{item.label}</a>
            </li>
          ))}
        </ul>
      ) : null}
    </header>
  )
}

export function Section({
  id,
  title,
  children,
}: {
  id: string
  title: string
  children: ReactNode
}) {
  return (
    <section className="section" id={id}>
      <h2>{title}</h2>
      {children}
    </section>
  )
}

export function FeatureGrid({
  items,
}: {
  items: { title: string; body: string }[]
}) {
  return (
    <div className="grid-2">
      {items.map((item) => (
        <article key={item.title} className="feature-card">
          <h4>{item.title}</h4>
          <p>{item.body}</p>
        </article>
      ))}
    </div>
  )
}

export function DocPager({ path }: { path: string }) {
  const { prev, next } = getNeighbors(path)
  return (
    <nav className="pager" aria-label="Pagination">
      {prev ? <PagerLink item={prev} direction="prev" /> : <span />}
      {next ? <PagerLink item={next} direction="next" /> : <span />}
    </nav>
  )
}

function PagerLink({ item, direction }: { item: NavItem; direction: 'prev' | 'next' }) {
  return (
    <Link to={item.path} className={direction === 'next' ? 'next' : undefined}>
      <span className="label">{direction === 'prev' ? 'Previous' : 'Next'}</span>
      <span className="title">{item.short}</span>
    </Link>
  )
}
