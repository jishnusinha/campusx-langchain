import { useEffect, useState } from 'react'
import { Link, useLocation } from 'react-router-dom'

export type TocItem = {
  id: string
  label: string
  depth: 2 | 3
}

function collectHeadings(root: HTMLElement | null, chaptersOnly: boolean): TocItem[] {
  if (!root) return []
  const items: TocItem[] = []
  const seen = new Set<string>()

  const push = (id: string, label: string, depth: 2 | 3) => {
    if (!id || seen.has(id) || !label.trim()) return
    seen.add(id)
    items.push({ id, label: label.trim(), depth })
  }

  root.querySelectorAll('section.section[id]').forEach((section) => {
    const heading = section.querySelector('h2')
    push(section.id, heading?.textContent ?? section.id, 2)
  })

  const headingSelector = chaptersOnly ? 'h2[id^="ch-"]' : 'h2[id], h3[id]'
  root.querySelectorAll(headingSelector).forEach((heading) => {
    const depth = heading.tagName === 'H3' ? 3 : 2
    push(heading.id, heading.textContent ?? heading.id, depth)
  })

  return items
}

export function usePageToc(enabled: boolean, chaptersOnly = false) {
  const location = useLocation()
  const [items, setItems] = useState<TocItem[]>([])
  const [activeId, setActiveId] = useState('')

  useEffect(() => {
    if (!enabled) {
      setItems([])
      setActiveId('')
      return
    }

    const root = document.getElementById('main-content')
    let timer = 0
    const refresh = () => setItems(collectHeadings(root, chaptersOnly))
    const schedule = () => {
      window.clearTimeout(timer)
      timer = window.setTimeout(refresh, 80)
    }
    refresh()

    const observer = new MutationObserver(schedule)
    if (root) observer.observe(root, { childList: true, subtree: true })
    const later = window.setTimeout(refresh, 400)

    return () => {
      observer.disconnect()
      window.clearTimeout(timer)
      window.clearTimeout(later)
    }
  }, [enabled, chaptersOnly, location.pathname, location.hash])

  useEffect(() => {
    if (!enabled || items.length === 0) return

    const headings = items
      .map((item) => document.getElementById(item.id))
      .filter((node): node is HTMLElement => Boolean(node))

    if (headings.length === 0) return

    const spy = new IntersectionObserver(
      (entries) => {
        const visible = entries
          .filter((entry) => entry.isIntersecting)
          .sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top)
        if (visible[0]?.target.id) setActiveId(visible[0].target.id)
      },
      { rootMargin: '-18% 0px -68% 0px', threshold: [0, 1] },
    )

    headings.forEach((heading) => spy.observe(heading))
    return () => spy.disconnect()
  }, [enabled, items])

  return { items, activeId }
}

export function OnThisPage({ items, activeId }: { items: TocItem[]; activeId: string }) {
  if (items.length === 0) return null

  return (
    <aside className="page-toc" aria-label="On this page">
      <div className="page-toc-inner">
        <p className="page-toc-title">On this page</p>
        <nav>
          {items.map((item) => (
            <Link
              key={item.id}
              to={`#${item.id}`}
              className={`${item.depth === 3 ? 'depth-3' : ''}${activeId === item.id ? ' active' : ''}`}
            >
              {item.label}
            </Link>
          ))}
        </nav>
      </div>
    </aside>
  )
}
