import { useEffect, useMemo, useRef, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { CodeBlock } from '../../components/CodeBlock'
import { DocHero, DocPager } from '../../components/DocPrimitives'
import catalogJson from '../../syntax-guide/catalog.json'
import type {
  SyntaxCatalog,
  SyntaxChallenge,
  SyntaxEntry,
  SyntaxImplementation,
  SyntaxImplementations,
} from '../../syntax-guide/types'

const catalog = catalogJson as SyntaxCatalog
const FAVORITE_KEY = 'campusx-syntax-favorites'

type VariantKey = 'beginner' | 'industry' | 'compact'

const VARIANT_ORDER: VariantKey[] = ['beginner', 'industry', 'compact']

function readFavorites(): string[] {
  try {
    const raw = localStorage.getItem(FAVORITE_KEY)
    return raw ? (JSON.parse(raw) as string[]) : []
  } catch {
    return []
  }
}

function fallbackImplementation(
  label: string,
  code: string,
  expected: string,
  setup: string,
  classification: string,
  language: string,
): SyntaxImplementation {
  return { label, code, expected, setup, classification, language }
}

function entryImplementations(entry: SyntaxEntry): SyntaxImplementations {
  if (entry.implementations?.beginner && entry.implementations?.industry) {
    return entry.implementations
  }
  return {
    beginner: fallbackImplementation(
      'From scratch — Beginner-friendly',
      entry.code,
      entry.expected,
      entry.setup,
      entry.classification,
      entry.language,
    ),
    industry: fallbackImplementation(
      'Industry implementation — Framework or library',
      entry.code,
      entry.expected,
      entry.setup,
      entry.classification,
      entry.language,
    ),
  }
}

function challengeImplementations(challenge: SyntaxChallenge): SyntaxImplementations {
  if (challenge.implementations?.beginner && challenge.implementations?.industry) {
    return challenge.implementations
  }
  return {
    beginner: fallbackImplementation(
      'From scratch — Beginner-friendly',
      challenge.solution,
      'See the worked solution output.',
      'Python 3.11+.',
      'Standalone — Offline',
      'python',
    ),
    industry: fallbackImplementation(
      'Industry implementation — Framework or library',
      challenge.solution,
      'See the worked solution output.',
      'Python 3.11+.',
      'Standalone — Offline',
      'python',
    ),
  }
}

function implementationHaystack(implementations?: SyntaxImplementations) {
  if (!implementations) return ''
  return VARIANT_ORDER.map((key) => {
    const variant = implementations[key]
    if (!variant) return ''
    return [variant.label, variant.code, variant.expected, variant.setup, variant.classification].join(' ')
  }).join(' ')
}

function matchesQuery(entry: SyntaxEntry, query: string) {
  const haystack = [
    entry.title,
    entry.when,
    entry.setup,
    entry.code,
    entry.expected,
    entry.interview,
    entry.mistake,
    entry.keywords.join(' '),
    entry.classification,
    implementationHaystack(entry.implementations),
  ]
    .join(' ')
    .toLowerCase()
  return haystack.includes(query)
}

function ImplementationSwitcher({
  implementations,
  title,
}: {
  implementations: SyntaxImplementations
  title: string
}) {
  const available = VARIANT_ORDER.filter((key) => implementations[key])
  const [active, setActive] = useState<VariantKey>('beginner')
  const selected = implementations[active] ?? implementations.beginner
  const language = selected.language ?? 'python'

  return (
    <div className="impl-switcher">
      <div className="impl-tabs" role="tablist" aria-label={`${title} implementations`}>
        {available.map((key) => {
          const variant = implementations[key]
          if (!variant) return null
          return (
            <button
              key={key}
              type="button"
              role="tab"
              aria-selected={active === key}
              className={`syntax-chip${active === key ? ' active' : ''}`}
              onClick={() => setActive(key)}
            >
              {variant.label}
            </button>
          )
        })}
      </div>
      <p className="impl-setup">
        <strong>This variant:</strong> {selected.setup}
      </p>
      <CodeBlock
        code={selected.code}
        language={language}
        title={`${title} — ${selected.label}`}
        classification={selected.classification}
      />
      <p>
        <strong>Expected output:</strong> {selected.expected}
      </p>
    </div>
  )
}

function EntryCard({
  entry,
  favorites,
  onToggle,
}: {
  entry: SyntaxEntry
  favorites: string[]
  onToggle: (id: string) => void
}) {
  const saved = favorites.includes(entry.id)
  const implementations = entryImplementations(entry)
  return (
    <article className="syntax-entry" id={entry.id}>
      <h2>{entry.title}</h2>
      <div className="syntax-meta">
        <p>
          <strong>When to use:</strong> {entry.when}
        </p>
        <p>
          <strong>Required setup:</strong> {entry.setup}
        </p>
        <p>
          <strong>Classification:</strong> {entry.classification}
        </p>
      </div>
      <div className="syntax-actions">
        <button type="button" className="btn btn-ghost" onClick={() => onToggle(entry.id)}>
          {saved ? 'Bookmarked' : 'Bookmark pattern'}
        </button>
        <Link to={entry.lesson}>Open detailed lesson</Link>
      </div>
      <ImplementationSwitcher implementations={implementations} title={entry.title} />
      <p>
        <strong>Input/output types:</strong> {entry.types}
      </p>
      <p>
        <strong>Important parameters:</strong> {entry.params}
      </p>
      <p>
        <strong>Interview explanation:</strong> {entry.interview}
      </p>
      <p>
        <strong>Common mistake:</strong> {entry.mistake}
      </p>
      {entry.related.length > 0 ? (
        <p>
          <strong>Related patterns:</strong>{' '}
          {entry.related.map((id, index) => (
            <span key={id}>
              {index > 0 ? ', ' : ''}
              <Link to={`/syntax-guide/all#${id}`}>{id}</Link>
            </span>
          ))}
        </p>
      ) : null}
    </article>
  )
}

function ChallengeCard({ challenge }: { challenge: SyntaxChallenge }) {
  const [hint, setHint] = useState(false)
  const [revealed, setRevealed] = useState(false)
  const implementations = challengeImplementations(challenge)
  return (
    <article className="syntax-entry" id={challenge.id}>
      <h2>{challenge.title}</h2>
      <p>
        <strong>Interview problem:</strong> {challenge.prompt}
      </p>
      <p>
        <strong>Input and expected output:</strong> {challenge.io}
      </p>
      {challenge.interviewContrast ? (
        <p>
          <strong>From-scratch versus production:</strong> {challenge.interviewContrast}
        </p>
      ) : null}
      <div className="syntax-actions">
        <button type="button" className="btn btn-ghost" onClick={() => setHint((value) => !value)}>
          {hint ? 'Hide hint' : 'Show hint'}
        </button>
        <button type="button" className="btn btn-primary" onClick={() => setRevealed((value) => !value)}>
          {revealed ? 'Hide solution' : 'Reveal solution'}
        </button>
        <Link to={challenge.lesson}>Open theoretical lesson</Link>
      </div>
      {hint ? (
        <div className="reveal-panel">
          <p>{challenge.hint}</p>
        </div>
      ) : null}
      {revealed ? (
        <div className="reveal-panel">
          <ImplementationSwitcher implementations={implementations} title={`${challenge.title} solution`} />
          <p>
            <strong>Explanation:</strong> {challenge.explanation}
          </p>
          <p>
            <strong>Complexity:</strong> {challenge.complexity}
          </p>
          <p>
            <strong>Common mistakes:</strong> {challenge.mistakes}
          </p>
          <p>
            <strong>Follow-up questions:</strong> {challenge.followups}
          </p>
          {challenge.whenToUse ? (
            <p>
              <strong>When to use each approach:</strong> {challenge.whenToUse}
            </p>
          ) : null}
          <p>
            <strong>Related syntax:</strong>{' '}
            {challenge.related.map((id, index) => (
              <span key={id}>
                {index > 0 ? ', ' : ''}
                <Link to={`/syntax-guide/all#${id}`}>{id}</Link>
              </span>
            ))}
          </p>
        </div>
      ) : (
        <p>Try the problem first. The working solution stays hidden until you reveal it.</p>
      )}
    </article>
  )
}

function useSyntaxState() {
  const [query, setQuery] = useState('')
  const [category, setCategory] = useState('all')
  const [favorites, setFavorites] = useState<string[]>(() => readFavorites())
  const [favoritesOnly, setFavoritesOnly] = useState(false)

  function toggleFavorite(id: string) {
    setFavorites((prev) => {
      const next = prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id]
      localStorage.setItem(FAVORITE_KEY, JSON.stringify(next))
      return next
    })
  }

  return { query, setQuery, category, setCategory, favorites, favoritesOnly, setFavoritesOnly, toggleFavorite }
}

function useSearchHotkey(inputRef: { current: HTMLInputElement | null }) {
  useEffect(() => {
    function onKey(event: KeyboardEvent) {
      if (event.key === '/' && !(event.target instanceof HTMLInputElement) && !(event.target instanceof HTMLTextAreaElement)) {
        event.preventDefault()
        inputRef.current?.focus()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [inputRef])
}

export function SyntaxGuideOverview() {
  const state = useSyntaxState()
  const searchRef = useRef<HTMLInputElement>(null)
  useSearchHotkey(searchRef)
  const filtered = useMemo(() => {
    const q = state.query.trim().toLowerCase()
    return catalog.entries.filter((entry) => {
      if (state.category !== 'all' && entry.category !== state.category) return false
      if (state.favoritesOnly && !state.favorites.includes(entry.id)) return false
      return !q || matchesQuery(entry, q)
    })
  }, [state.query, state.category, state.favoritesOnly, state.favorites])

  return (
    <article>
      <DocHero
        kicker="Reference"
        title="Syntax Guide — AI Engineering Interview Handbook"
        subtitle="A searchable, copyable coding reference for interviews, live exercises and revision. This handbook sits beside the 129-lesson curriculum and does not replace the theoretical chapters."
        toc={catalog.categories.map((category) => ({ id: category.id, label: category.title }))}
      />
      <p>
        Search pattern names, imports, keywords such as <code>TypedDict</code>, <code>Send</code>,{' '}
        <code>FAISS</code>, <code>GEval</code>, <code>RRF</code> or <code>NameError</code>. These
        practice items are revision aids. They do not guarantee interview success.
      </p>
      <div className="syntax-toolbar">
        <input
          ref={searchRef}
          className="syntax-search"
          value={state.query}
          onChange={(event) => state.setQuery(event.target.value)}
          placeholder="Search patterns, imports, keywords…  Press / to focus"
          aria-label="Search syntax guide"
        />
        <div className="syntax-filters">
          <button
            type="button"
            className={`syntax-chip${state.category === 'all' ? ' active' : ''}`}
            onClick={() => state.setCategory('all')}
          >
            All patterns
          </button>
          {catalog.categories.map((category) => (
            <button
              key={category.id}
              type="button"
              className={`syntax-chip${state.category === category.id ? ' active' : ''}`}
              onClick={() => state.setCategory(category.id)}
            >
              {category.title}
            </button>
          ))}
          <button
            type="button"
            className={`syntax-chip${state.favoritesOnly ? ' active' : ''}`}
            onClick={() => state.setFavoritesOnly((value) => !value)}
          >
            Bookmarks
          </button>
        </div>
      </div>
      <section className="section" id="revision-paths">
        <h2>Interview revision paths</h2>
        <h3>30-minute revision</h3>
        <ul>
          {catalog.revision.thirty.map((id) => (
            <li key={id}>
              <Link to={`/syntax-guide/all#${id}`}>{id}</Link>
            </li>
          ))}
        </ul>
        <h3>Two-hour preparation</h3>
        <ul>
          {catalog.revision.twoHour.map((id) => (
            <li key={id}>
              <Link to={`/syntax-guide/interview#${id}`}>{id}</Link>
            </li>
          ))}
        </ul>
        <h3>Full hands-on mock interview</h3>
        <p>
          Build a small RAG application, evaluate its output, implement one improvement, and explain
          production trade-offs. Use the linked entries rather than copying a second set of snippets.
        </p>
        <ul>
          {catalog.revision.mock.map((id) => (
            <li key={id}>
              <Link to={id.startsWith('challenge-') ? `/syntax-guide/interview#${id}` : `/syntax-guide/all#${id}`}>
                {id}
              </Link>
            </li>
          ))}
        </ul>
      </section>
      <p>
        {filtered.length} matching patterns. Open a category for a quieter reading view, or use{' '}
        <Link to="/syntax-guide/all">All Patterns</Link> and{' '}
        <Link to="/syntax-guide/interview">Interview practice</Link>.
      </p>
      {filtered.map((entry) => (
        <EntryCard
          key={entry.id}
          entry={entry}
          favorites={state.favorites}
          onToggle={state.toggleFavorite}
        />
      ))}
      <DocPager path="/syntax-guide" />
    </article>
  )
}

export function SyntaxGuideAll() {
  return <SyntaxGuideOverview />
}

export function SyntaxGuideCategory() {
  const { categoryId } = useParams()
  const category = catalog.categories.find((item) => item.id === categoryId)
  const entries = catalog.entries.filter((entry) => entry.category === categoryId)
  const [favorites, setFavorites] = useState<string[]>(() => readFavorites())

  function toggleFavorite(id: string) {
    setFavorites((prev) => {
      const next = prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id]
      localStorage.setItem(FAVORITE_KEY, JSON.stringify(next))
      return next
    })
  }

  if (!category) {
    return (
      <article>
        <h1>Unknown syntax category</h1>
        <Link to="/syntax-guide">Back to the Syntax Guide</Link>
      </article>
    )
  }

  return (
    <article>
      <DocHero
        kicker="Syntax Guide"
        title={category.title}
        subtitle="Copy a standalone pattern, check the expected output, then return to the full lesson if you need the theory."
        toc={entries.map((entry) => ({ id: entry.id, label: entry.title }))}
      />
      {entries.map((entry) => (
        <EntryCard key={entry.id} entry={entry} favorites={favorites} onToggle={toggleFavorite} />
      ))}
      <DocPager path="/syntax-guide" />
    </article>
  )
}

export function SyntaxGuideInterview() {
  return (
    <article>
      <DocHero
        kicker="Syntax Guide"
        title="Interview coding patterns and mini challenges"
        subtitle="Read the problem, try a solution, then reveal the worked answer. These drills support practice; they do not guarantee interview success."
        toc={catalog.challenges.map((challenge) => ({ id: challenge.id, label: challenge.title }))}
      />
      {catalog.challenges.map((challenge) => (
        <ChallengeCard key={challenge.id} challenge={challenge} />
      ))}
      <DocPager path="/syntax-guide" />
    </article>
  )
}
