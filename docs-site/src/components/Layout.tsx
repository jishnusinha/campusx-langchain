import { useEffect, useMemo, useState } from 'react'
import { Link, NavLink, Outlet, useLocation } from 'react-router-dom'
import { getItemByPath, navGroups, navItems } from '../data/nav'

export function Layout() {
  const location = useLocation()
  const [open, setOpen] = useState(false)
  const [query, setQuery] = useState('')
  const current = getItemByPath(location.pathname)

  useEffect(() => {
    setOpen(false)
    if (location.hash) {
      const id = decodeURIComponent(location.hash.slice(1))
      const scrollToHash = () => {
        document.getElementById(id)?.scrollIntoView({ behavior: 'smooth', block: 'start' })
      }
      window.requestAnimationFrame(scrollToHash)
      const first = window.setTimeout(scrollToHash, 350)
      const second = window.setTimeout(scrollToHash, 1100)
      return () => {
        window.clearTimeout(first)
        window.clearTimeout(second)
      }
    }
    window.scrollTo(0, 0)
  }, [location.pathname, location.hash])

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    if (!q) return navItems
    return navItems.filter((item) => {
      const haystack = [
        item.title,
        item.short,
        item.description,
        item.video,
        ...(item.chapters?.map((chapter) => chapter.label) ?? []),
      ]
        .join(' ')
        .toLowerCase()
      return haystack.includes(q)
    })
  }, [query])

  const grouped = navGroups
    .map((group) => ({
      group,
      items: filtered.filter((item) => item.group === group),
    }))
    .filter((entry) => entry.items.length > 0)

  return (
    <div className="app-shell">
      <div
        className={`overlay ${open ? 'show' : ''}`}
        onClick={() => setOpen(false)}
        aria-hidden={!open}
      />
      <aside className={`sidebar ${open ? 'open' : ''}`}>
        <Link to="/" className="sidebar-brand" onClick={() => setOpen(false)}>
          <div className="sidebar-brand-mark">LX</div>
          <div className="sidebar-brand-text">
            <strong>LangChain Notes</strong>
            <span>CampusX playlist companion</span>
          </div>
        </Link>

        <input
          className="sidebar-search"
          placeholder="Search topics…"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          aria-label="Search documentation"
        />

        {grouped.map(({ group, items }) => (
          <div className="nav-group" key={group}>
            <div className="nav-group-title">{group}</div>
            {items.map((item) => (
              <div key={item.path}>
                <NavLink
                  to={item.path}
                  end={item.path === '/advanced-rag' || item.path === '/langgraph' || item.path === '/langsmith'}
                  className={({ isActive }) => `nav-link${isActive ? ' active' : ''}`}
                  onClick={() => setOpen(false)}
                >
                  <span className="nav-index">{item.id}</span>
                  <span>{item.short}</span>
                </NavLink>
                {current?.path === item.path && item.chapters ? (
                  <div className="nav-chapters">
                    {item.chapters.map((chapter) => (
                      <a
                        key={chapter.id}
                        href={`#${chapter.id}`}
                        className="nav-chapter"
                        onClick={() => setOpen(false)}
                      >
                        {chapter.label}
                      </a>
                    ))}
                  </div>
                ) : null}
              </div>
            ))}
          </div>
        ))}
      </aside>

      <div className="main-column">
        <header className="topbar">
          <button type="button" className="menu-btn" onClick={() => setOpen(true)}>
            Menu
          </button>
          <div className="topbar-meta">
            {current ? (
              <>
                <span className="pill accent">{current.video}</span>
                <span className="pill">{current.group}</span>
              </>
            ) : (
              <span className="pill accent">Overview</span>
            )}
          </div>
          <span className="pill">Premium docs</span>
        </header>
        <main className="content-wrap">
          <Outlet />
        </main>
      </div>
    </div>
  )
}
