import { useEffect, useMemo, useRef, useState } from 'react'
import { Link, NavLink, Outlet, useLocation } from 'react-router-dom'
import { getItemByPath, navItems } from '../data/nav'
import { llmEvalsTitle } from '../lib/llmEvals'
import { OnThisPage, usePageToc } from './OnThisPage'

const GROUP_STATE_KEY = 'campusx-notebook-nav-groups'
const BOOKMARK_KEY = 'campusx-notebook-bookmarks'

const curricula = [
  {
    id: 'python-refresher',
    title: 'Python Refresher for AI Engineering',
    groups: ['Python Refresher for AI Engineering'],
  },
  {
    id: 'langchain',
    title: 'LangChain Foundations',
    groups: [
      'Foundations',
      'Core Building Blocks',
      'Orchestration',
      'RAG Pipeline',
      'RAG Applications',
      'Agents & Tools',
    ],
  },
  {
    id: 'advanced-rag',
    title: 'Advanced RAG Engineering',
    groups: ['Advanced RAG Engineering'],
  },
  {
    id: 'langgraph',
    title: 'LangGraph Engineering',
    groups: ['LangGraph Engineering'],
  },
  {
    id: 'langsmith',
    title: 'LangSmith & Advanced Agent Engineering',
    groups: ['LangSmith & Advanced Agent Engineering'],
  },
  {
    id: 'llm-evals',
    title: llmEvalsTitle,
    groups: [llmEvalsTitle],
  },
  {
    id: 'syntax-guide',
    title: 'Syntax Guide',
    groups: ['Syntax Guide'],
  },
] as const

function readJson<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key)
    return raw ? (JSON.parse(raw) as T) : fallback
  } catch {
    return fallback
  }
}

function prefersReducedMotion() {
  return window.matchMedia('(prefers-reduced-motion: reduce)').matches
}

export function Layout() {
  const location = useLocation()
  const [open, setOpen] = useState(false)
  const [isMobile, setIsMobile] = useState(false)
  const [query, setQuery] = useState('')
  const [progress, setProgress] = useState(0)
  const [showTop, setShowTop] = useState(false)
  const [activeHash, setActiveHash] = useState('')
  const [groupState, setGroupState] = useState<Record<string, boolean>>(() =>
    readJson(GROUP_STATE_KEY, {}),
  )
  const [bookmarks, setBookmarks] = useState<string[]>(() => readJson(BOOKMARK_KEY, []))
  const sidebarRef = useRef<HTMLElement>(null)
  const menuBtnRef = useRef<HTMLButtonElement>(null)
  const lastFocusRef = useRef<HTMLElement | null>(null)
  const current = getItemByPath(location.pathname)
  const isHome = location.pathname === '/'
  const isLlmEvalsModule = current?.group === llmEvalsTitle && Boolean(current.chapters)
  const { items: tocItems, activeId } = usePageToc(!isHome, isLlmEvalsModule)
  const bookmarked = bookmarks.includes(location.pathname)

  useEffect(() => {
    const media = window.matchMedia('(max-width: 1023px)')
    const sync = () => setIsMobile(media.matches)
    sync()
    media.addEventListener('change', sync)
    return () => media.removeEventListener('change', sync)
  }, [])

  useEffect(() => {
    setOpen(false)
    setActiveHash(location.hash.replace(/^#/, ''))
    if (location.hash) {
      const id = decodeURIComponent(location.hash.slice(1))
      const behavior: ScrollBehavior = prefersReducedMotion() ? 'auto' : 'smooth'
      const scrollToHash = () => {
        document.getElementById(id)?.scrollIntoView({ behavior, block: 'start' })
      }
      const frame = window.requestAnimationFrame(scrollToHash)
      const first = window.setTimeout(scrollToHash, 350)
      const second = window.setTimeout(scrollToHash, 1100)
      const third = window.setTimeout(scrollToHash, 1900)
      const fourth = window.setTimeout(scrollToHash, 2800)
      return () => {
        window.cancelAnimationFrame(frame)
        window.clearTimeout(first)
        window.clearTimeout(second)
        window.clearTimeout(third)
        window.clearTimeout(fourth)
      }
    }
    window.scrollTo(0, 0)
  }, [location.pathname, location.hash])

  useEffect(() => {
    const updateProgress = () => {
      const max = document.documentElement.scrollHeight - window.innerHeight
      setProgress(max > 0 ? Math.max(0, Math.min(1, window.scrollY / max)) : 0)
      setShowTop(window.scrollY > 640)
    }
    updateProgress()
    const main = document.getElementById('main-content')
    const resize = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(updateProgress)
    if (main) resize?.observe(main)
    window.addEventListener('scroll', updateProgress, { passive: true })
    window.addEventListener('resize', updateProgress)
    return () => {
      resize?.disconnect()
      window.removeEventListener('scroll', updateProgress)
      window.removeEventListener('resize', updateProgress)
    }
  }, [location.pathname])

  useEffect(() => {
    if (!current) return
    setGroupState((prev) => {
      if (prev[current.group] === true) return prev
      return { ...prev, [current.group]: true }
    })
  }, [current])

  useEffect(() => {
    localStorage.setItem(GROUP_STATE_KEY, JSON.stringify(groupState))
  }, [groupState])

  useEffect(() => {
    localStorage.setItem(BOOKMARK_KEY, JSON.stringify(bookmarks))
  }, [bookmarks])

  useEffect(() => {
    if (!open) return
    lastFocusRef.current = document.activeElement as HTMLElement
    const sidebar = sidebarRef.current
    const focusable = () =>
      sidebar
        ? Array.from(
            sidebar.querySelectorAll<HTMLElement>(
              'a[href], button:not([disabled]), input, [tabindex]:not([tabindex="-1"])',
            ),
          )
        : []

    window.setTimeout(() => focusable()[0]?.focus(), 0)
    document.body.style.overflow = 'hidden'

    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setOpen(false)
        return
      }
      if (event.key !== 'Tab') return
      const nodes = focusable()
      if (nodes.length === 0) return
      const first = nodes[0]
      const last = nodes[nodes.length - 1]
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault()
        last.focus()
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault()
        first.focus()
      }
    }

    document.addEventListener('keydown', onKey)
    return () => {
      document.body.style.overflow = ''
      document.removeEventListener('keydown', onKey)
      ;(lastFocusRef.current ?? menuBtnRef.current)?.focus()
    }
  }, [open])

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    if (!q) return navItems
    return navItems.filter((item) => {
      const haystack = [
        item.title,
        item.short,
        item.description,
        item.video,
        item.keywords ?? '',
        ...(item.chapters?.map((chapter) => chapter.label) ?? []),
      ]
        .join(' ')
        .toLowerCase()
      return haystack.includes(q)
    })
  }, [query])

  const searching = query.trim().length > 0

  function isGroupOpen(group: string) {
    if (searching) return true
    if (group in groupState) return groupState[group]
    return true
  }

  function toggleGroup(group: string) {
    setGroupState((prev) => ({ ...prev, [group]: !isGroupOpen(group) }))
  }

  function toggleBookmark() {
    setBookmarks((prev) =>
      prev.includes(location.pathname)
        ? prev.filter((path) => path !== location.pathname)
        : [...prev, location.pathname],
    )
  }

  return (
    <div className="app-shell">
      <a className="skip-link" href="#main-content">
        Skip to content
      </a>
      <div
        className={`overlay ${open ? 'show' : ''}`}
        onClick={() => setOpen(false)}
        aria-hidden={!open}
      />
      <aside
        id="site-nav"
        ref={sidebarRef}
        className={`sidebar ${open ? 'open' : ''}`}
        aria-label="Curriculum"
        aria-hidden={isMobile && !open}
        inert={isMobile && !open ? true : undefined}
      >
        <div className="sidebar-head">
          <button type="button" className="sidebar-close" onClick={() => setOpen(false)}>
            Close
          </button>
          <Link to="/" className="sidebar-brand" onClick={() => setOpen(false)}>
            <div className="sidebar-brand-mark">N</div>
            <div className="sidebar-brand-text">
              <strong>CampusX Notes</strong>
              <span>An AI engineer&apos;s notebook</span>
            </div>
          </Link>
          <input
            className="sidebar-search"
            placeholder="Search topics…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            aria-label="Search documentation"
          />
        </div>

        <nav className="sidebar-scroll" aria-label="Documentation">
          {curricula.map((curriculum) => {
            const groups = curriculum.groups
              .map((group) => ({
                group,
                items: filtered.filter((item) => item.group === group),
              }))
              .filter((entry) => entry.items.length > 0)
            if (groups.length === 0) return null

            return (
              <section className="nav-curriculum" key={curriculum.id}>
                <div className="nav-curriculum-title">{curriculum.title}</div>
                {groups.map(({ group, items }) => {
                  const expanded = isGroupOpen(group)
                  return (
                    <div className="nav-group" key={group}>
                      <button
                        type="button"
                        className="nav-group-toggle"
                        aria-expanded={expanded}
                        onClick={() => toggleGroup(group)}
                      >
                        <span>{group}</span>
                        <span className="nav-caret" aria-hidden="true">
                          {expanded ? '▾' : '▸'}
                        </span>
                      </button>
                      {expanded
                        ? items.map((item) => {
                            const showChapters =
                              Boolean(item.chapters) &&
                              (current?.path === item.path || searching)
                            return (
                              <div key={item.path}>
                                <NavLink
                                  to={item.path}
                                  end
                                  className={({ isActive }) => `nav-link${isActive ? ' active' : ''}`}
                                  onClick={() => setOpen(false)}
                                >
                                  <span className="nav-index">{item.id}</span>
                                  <span>{item.short}</span>
                                </NavLink>
                                {showChapters && item.chapters ? (
                                  <div className="nav-chapters">
                                    {item.chapters.map((chapter) => (
                                      <Link
                                        key={chapter.id}
                                        to={`${item.path}#${chapter.id}`}
                                        className={`nav-chapter${
                                          current?.path === item.path && activeHash === chapter.id
                                            ? ' active'
                                            : ''
                                        }`}
                                        aria-current={current?.path === item.path && activeHash === chapter.id ? 'location' : undefined}
                                        onClick={() => setOpen(false)}
                                      >
                                        {chapter.label}
                                      </Link>
                                    ))}
                                  </div>
                                ) : null}
                              </div>
                            )
                          })
                        : null}
                    </div>
                  )
                })}
              </section>
            )
          })}
          {filtered.length === 0 ? <p className="nav-empty">No matching topics.</p> : null}
        </nav>
      </aside>

      <div className="main-column">
        <header className="topbar">
          <button
            ref={menuBtnRef}
            type="button"
            className="menu-btn"
            aria-expanded={open}
            aria-controls="site-nav"
            onClick={() => setOpen(true)}
          >
            Menu
          </button>
          <nav className="breadcrumbs" aria-label="Breadcrumb">
            <Link to="/">Notes</Link>
            {current ? (
              <>
                <span aria-hidden="true">/</span>
                <span className="group-crumb">{current.group}</span>
                <span className="group-crumb" aria-hidden="true">
                  /
                </span>
                <span className="current">{current.short}</span>
              </>
            ) : (
              <>
                <span aria-hidden="true">/</span>
                <span className="current">Overview</span>
              </>
            )}
          </nav>
          <div className="topbar-actions">
            {!isHome ? (
              <button
                type="button"
                className="icon-btn"
                aria-pressed={bookmarked}
                onClick={toggleBookmark}
              >
                {bookmarked ? 'Bookmarked' : 'Bookmark'}
              </button>
            ) : null}
          </div>
          <div className="progress-track" aria-hidden="true">
            <div className="progress-bar" style={{ width: `${progress * 100}%` }} />
          </div>
        </header>
        <div className={`content-grid${!isHome && tocItems.length > 0 ? ' has-toc' : ''}`}>
          <main id="main-content" className={`content-wrap${isHome ? ' home-wrap' : ''}`} tabIndex={-1}>
            <Outlet />
          </main>
          {!isHome ? <OnThisPage items={tocItems} activeId={activeId} /> : null}
        </div>
      </div>

      <button
        type="button"
        className={`icon-btn back-to-top${showTop ? ' show' : ''}`}
        onClick={() =>
          window.scrollTo({ top: 0, behavior: prefersReducedMotion() ? 'auto' : 'smooth' })
        }
      >
        Back to top
      </button>
    </div>
  )
}
