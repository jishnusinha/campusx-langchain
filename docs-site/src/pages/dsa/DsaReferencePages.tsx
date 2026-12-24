import { useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { DocHero, Section } from '../../components/DocPrimitives'
import { CodeBlock } from '../../components/CodeBlock'
import { dsaPath, dsaTitle } from '../../lib/dsaWithPython'
import { readDsaProgress, resetDsaProgress } from '../../lib/dsaProgress'
import { dsaExercises } from '../../dsa-with-python/exercises'
import {
  complexityRows,
  jsComparisons,
  mistakes,
  repositoryDecoder,
  syntaxDecoder,
  templates,
} from '../../dsa-with-python/reference'
import { DsaPager, ExerciseCard, ProgressSummary } from '../../dsa-with-python/components'

export function DsaJsToPython() {
  const [query, setQuery] = useState('')
  const rows = jsComparisons.filter((row) =>
    `${row.title} ${row.js} ${row.py} ${row.trap}`.toLowerCase().includes(query.trim().toLowerCase()),
  )
  return (
    <article className="dsa-page">
      <DocHero kicker={dsaTitle} title="JavaScript to Python comparisons" subtitle="Searchable comparisons, including the places where the languages are not equivalent." />
      <Section id="search" title="Search">
        <input className="sidebar-search" value={query} onChange={(event) => setQuery(event.target.value)} aria-label="Search comparisons" />
      </Section>
      {rows.map((row) => (
        <Section key={row.id} id={row.id} title={row.title}>
          <div className="dsa-compare">
            <CodeBlock code={row.js} language="javascript" title="JavaScript" classification="Illustrative Excerpt" />
            <CodeBlock code={row.py} language="python" title="Python" classification="Standalone — Offline" />
          </div>
          <p>{row.trap}</p>
        </Section>
      ))}
      <DsaPager path={`${dsaPath}/js-to-python`} />
    </article>
  )
}

export function DsaSyntaxDecoder() {
  return (
    <article className="dsa-page">
      <DocHero kicker={dsaTitle} title="Python syntax decoder" subtitle="Small examples, outputs and lesson links for syntax that appears on this site." />
      {syntaxDecoder.map((entry) => (
        <Section key={entry.id} id={entry.id} title={entry.token}>
          <CodeBlock code={entry.example} language="python" title={entry.token} classification="Illustrative Excerpt" />
          <p>
            <strong>Output or meaning.</strong> {entry.output}
          </p>
          <p>
            <Link to={entry.lesson}>Related lesson</Link>
          </p>
        </Section>
      ))}
      <DsaPager path={`${dsaPath}/syntax-decoder`} />
    </article>
  )
}

export function DsaTemplates() {
  return (
    <article className="dsa-page">
      <DocHero kicker={dsaTitle} title="Algorithm templates" subtitle="Sixteen reusable patterns. Union-find, topological sort and Dijkstra extend beyond the core week." />
      {templates.map((item) => (
        <Section key={item.id} id={item.id} title={item.title}>
          <p><strong>Recognition.</strong> {item.cue}</p>
          <p><strong>Invariant.</strong> {item.invariant}</p>
          <CodeBlock code={item.code} language="python" title={item.title} classification="Illustrative Excerpt" />
          <p><strong>Complexity.</strong> {item.complexity}</p>
          <p><strong>Pitfall.</strong> {item.pitfall}</p>
          <p><Link to={item.practice}>Practice link</Link></p>
        </Section>
      ))}
      <DsaPager path={`${dsaPath}/templates`} />
    </article>
  )
}

export function DsaComplexity() {
  return (
    <article className="dsa-page">
      <DocHero kicker={dsaTitle} title="Complexity reference" subtitle="Collection costs, amortized time, and auxiliary versus output space." />
      <Section id="costs" title="Collection costs">
        <div className="table-wrap">
          <table className="compare-table">
            <thead>
              <tr><th>Operation</th><th>Cost</th><th>Note</th></tr>
            </thead>
            <tbody>
              {complexityRows.map((row) => (
                <tr key={row[0]}><td>{row[0]}</td><td>{row[1]}</td><td>{row[2]}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
        <p>Auxiliary space is extra memory beyond the input. Output storage is the answer itself. A returned list of n items uses O(n) output space even when the algorithm uses O(1) auxiliary space.</p>
      </Section>
      <DsaPager path={`${dsaPath}/complexity`} />
    </article>
  )
}

export function DsaMistakes() {
  return (
    <article className="dsa-page">
      <DocHero kicker={dsaTitle} title="Common Python mistakes" subtitle="Broken and fixed pairs with the behavior you should predict first." />
      {mistakes.map((item) => (
        <Section key={item.id} id={item.id} title={item.id.replace('-', ' ')}>
          <p>{item.predict}</p>
          <CodeBlock code={item.broken} language="python" title="Broken" classification="Expected Failure" />
          <CodeBlock code={item.fixed} language="python" title="Fixed" classification="Standalone — Offline" />
        </Section>
      ))}
      <DsaPager path={`${dsaPath}/mistakes`} />
    </article>
  )
}

export function DsaRepositoryDecoder() {
  return (
    <article className="dsa-page">
      <DocHero kicker={dsaTitle} title="Repository decoder" subtitle="Eight worked readings of current site snippets. Adaptations are labelled." />
      {repositoryDecoder.map((item) => (
        <Section key={item.id} id={item.id} title={item.title}>
          <p><Link to={item.source}>Source page and section</Link></p>
          <p><strong>Python prerequisites.</strong> {item.prereq}</p>
          <p><strong>Input and output.</strong> {item.io}</p>
          <p><strong>Trace.</strong> {item.trace}</p>
          <CodeBlock code={item.expanded} language="python" title="Expanded equivalent" classification="Illustrative Excerpt" />
          <p><strong>JavaScript analogy.</strong> {item.js}</p>
          <p><strong>Edge case.</strong> {item.edge}</p>
          <p><strong>Adaptation.</strong> {item.adaptation}</p>
          <p><Link to={item.day}>Back to the related day</Link></p>
        </Section>
      ))}
      <DsaPager path={`${dsaPath}/repository-decoder`} />
    </article>
  )
}

export function DsaPractice() {
  const [day, setDay] = useState('all')
  const [kind, setKind] = useState('all')
  const [pattern, setPattern] = useState('all')
  const [status, setStatus] = useState('all')
  const [revision, setRevision] = useState(false)
  const progress = readDsaProgress()
  const patterns = [...new Set(dsaExercises.map((item) => item.pattern))]

  const visible = useMemo(() => {
    return dsaExercises.filter((item) => {
      const entry = progress.exercises[item.id]
      if (revision && !(entry.bookmarked || entry.status === 'retry')) return false
      if (day !== 'all' && String(item.day) !== day) return false
      if (kind !== 'all' && item.kind !== kind) return false
      if (pattern !== 'all' && item.pattern !== pattern) return false
      if (status !== 'all' && entry.status !== status) return false
      return true
    })
  }, [day, kind, pattern, progress.exercises, revision, status])

  return (
    <article className="dsa-page">
      <DocHero kicker={dsaTitle} title="Practice and revision" subtitle="Filter by day, type, pattern and status. Mock questions hide their pattern until you attempt them." />
      <Section id="filters" title="Filters">
        <div className="dsa-filters">
          <label>Day<select value={day} onChange={(event) => setDay(event.target.value)}><option value="all">All</option>{[1, 2, 3, 4, 5, 6, 7].map((value) => <option key={value} value={value}>{value}</option>)}</select></label>
          <label>Type<select value={kind} onChange={(event) => setKind(event.target.value)}><option value="all">All</option><option value="ai">AI</option><option value="dsa">DSA</option></select></label>
          <label>Pattern<select value={pattern} onChange={(event) => setPattern(event.target.value)}><option value="all">All</option>{patterns.map((value) => <option key={value} value={value}>{value}</option>)}</select></label>
          <label>Status<select value={status} onChange={(event) => setStatus(event.target.value)}><option value="all">All</option><option value="unattempted">Unattempted</option><option value="attempted">Attempted</option><option value="guided">Guided</option><option value="solved-independently">Solved independently</option><option value="retry">Retry</option></select></label>
          <label><input type="checkbox" checked={revision} onChange={(event) => setRevision(event.target.checked)} /> Revision view</label>
        </div>
        <ProgressSummary />
        <button
          type="button"
          className="btn btn-ghost"
          onClick={() => {
            if (window.confirm('Reset only DSA with Python progress? Other bookmarks and Syntax Guide favorites stay unchanged.')) {
              resetDsaProgress()
              window.location.reload()
            }
          }}
        >
          Reset module progress
        </button>
      </Section>
      <Section id="items" title="Exercises">
        {visible.map((item) => (
          <ExerciseCard key={item.id} id={item.id} mock={item.day === 7 && item.kind === 'dsa'} />
        ))}
      </Section>
      <DsaPager path={`${dsaPath}/practice`} />
    </article>
  )
}

export function DsaUnknown() {
  return (
    <article className="dsa-page">
      <DocHero kicker={dsaTitle} title="Unknown DSA with Python page" subtitle="That slug is not part of this module." />
      <p><Link to={dsaPath}>Return to the overview</Link></p>
    </article>
  )
}
