import { useEffect, useMemo, useState, type ReactNode } from 'react'
import { Link } from 'react-router-dom'
import { CodeBlock } from '../components/CodeBlock'
import { Callout } from '../components/Callout'
import { getDsaNeighbors, type DsaExercise, type DsaExerciseStatus } from '../lib/dsaWithPython'
import { readDsaProgress, updateExercise, writeDsaProgress } from '../lib/dsaProgress'
import { getExercise } from './exercises'

const STATUS_LABELS: Record<DsaExerciseStatus, string> = {
  unattempted: 'Unattempted',
  attempted: 'Attempted',
  guided: 'Guided completion',
  'solved-independently': 'Solved independently',
  retry: 'Marked for retry',
}

export function DsaPager({ path }: { path: string }) {
  const { prev, next } = getDsaNeighbors(path)
  return (
    <nav className="pager" aria-label="DSA with Python pagination">
      {prev ? (
        <Link to={prev.path}>
          <span className="label">Previous</span>
          <span className="title">{prev.short}</span>
        </Link>
      ) : (
        <span />
      )}
      {next ? (
        <Link to={next.path} className="next">
          <span className="label">Next</span>
          <span className="title">{next.short}</span>
        </Link>
      ) : (
        <span />
      )}
    </nav>
  )
}

export function TimeBudget({
  blocks,
}: {
  blocks: readonly { id: string; label: string; minutes: number }[]
}) {
  const total = blocks.reduce((sum, block) => sum + block.minutes, 0)
  return (
    <div className="table-wrap">
      <table className="compare-table">
        <thead>
          <tr>
            <th>Block</th>
            <th>Minutes</th>
          </tr>
        </thead>
        <tbody>
          {blocks.map((block) => (
            <tr key={block.id}>
              <td>{block.label}</td>
              <td>{block.minutes}</td>
            </tr>
          ))}
          <tr>
            <td>Total required</td>
            <td>{total}</td>
          </tr>
        </tbody>
      </table>
    </div>
  )
}

export function ComparePanels({
  js,
  py,
  jsTitle = 'JavaScript',
  pyTitle = 'Python',
}: {
  js: string
  py: string
  jsTitle?: string
  pyTitle?: string
}) {
  return (
    <div className="dsa-compare">
      <CodeBlock code={js} language="javascript" title={jsTitle} classification="Illustrative Excerpt" />
      <CodeBlock code={py} language="python" title={pyTitle} classification="Standalone — Offline" />
    </div>
  )
}

export function HiddenAnswer({ id, title, children }: { id: string; title: string; children: ReactNode }) {
  return (
    <details className="dsa-hidden" id={id}>
      <summary>{title}</summary>
      <div>{children}</div>
    </details>
  )
}

export function UnderstandPython({
  decoderId,
  repoId,
  children,
}: {
  decoderId: string
  repoId?: string
  children: ReactNode
}) {
  return (
    <details className="dsa-understand">
      <summary>Understand this Python</summary>
      <p>{children}</p>
      <p>
        <Link to={`/dsa-with-python/syntax-decoder#${decoderId}`}>Open the syntax decoder entry</Link>
        {repoId ? (
          <>
            {' · '}
            <Link to={`/dsa-with-python/repository-decoder#${repoId}`}>Open the repository decoder</Link>
          </>
        ) : null}
      </p>
    </details>
  )
}

export function useDsaProgress() {
  const [state, setState] = useState(() => readDsaProgress())
  const refresh = () => setState({ ...readDsaProgress() })
  return { state, refresh, setState }
}

export function ExerciseCard({
  id,
  mock = false,
}: {
  id: string
  mock?: boolean
}) {
  const exercise = getExercise(id)
  const { state, refresh } = useDsaProgress()
  const progress = state.exercises[id]
  const [hintOpen, setHintOpen] = useState(false)
  const [solutionOpen, setSolutionOpen] = useState(false)
  const [revealedMock, setRevealedMock] = useState(false)

  useEffect(() => {
    setHintOpen(Boolean(progress?.hintRevealed))
    setSolutionOpen(Boolean(progress?.solutionRevealed) && !mock)
  }, [id, mock, progress?.hintRevealed, progress?.solutionRevealed])

  if (!exercise || !progress) return null

  const showPattern = !mock || progress.mockAttempted || revealedMock
  const formatLabel =
    exercise.format === 'independent'
      ? `Independent attempt · ${exercise.minutes} min`
      : exercise.format === 'guided-trace'
        ? 'Guided trace · 10 min'
        : exercise.format === 'completion'
          ? 'Completion or debug · 10 min'
          : exercise.format === 'timed'
            ? `Timed attempt · ${exercise.minutes} min`
            : `${exercise.minutes} min`

  function setStatus(status: DsaExerciseStatus) {
    updateExercise(id, { status, mockAttempted: mock ? true : progress.mockAttempted })
    refresh()
  }

  return (
    <article className="dsa-exercise" id={id.toLowerCase()}>
      <header className="dsa-exercise-head">
        <h3>
          {exercise.id} · {exercise.title}
        </h3>
        <p>
          {formatLabel}
          {showPattern ? ` · ${exercise.pattern}` : ' · Pattern hidden until you attempt'}
        </p>
      </header>
      <p>{exercise.statement}</p>
      <p>
        <strong>Contract.</strong> {exercise.contract}
      </p>
      <p>
        <strong>Constraints.</strong> {exercise.constraints}
      </p>
      <p>
        <strong>Sample.</strong> {exercise.sample}
      </p>
      <p>
        <strong>Expected.</strong> {exercise.expected}
      </p>
      <p>
        Starter: <code>{exercise.starterFile}</code>
      </p>
      {exercise.starterCode ? (
        <CodeBlock code={exercise.starterCode} language="python" title={`${exercise.id} starter`} classification="Local Project Example" />
      ) : null}
      <div className="dsa-exercise-actions">
        <label>
          Status
          <select
            value={progress.status}
            onChange={(event) => setStatus(event.target.value as DsaExerciseStatus)}
          >
            {Object.entries(STATUS_LABELS).map(([value, label]) => (
              <option key={value} value={value}>
                {label}
              </option>
            ))}
          </select>
        </label>
        <button
          type="button"
          className="btn btn-ghost"
          aria-pressed={progress.bookmarked}
          onClick={() => {
            updateExercise(id, { bookmarked: !progress.bookmarked })
            refresh()
          }}
        >
          {progress.bookmarked ? 'Bookmarked' : 'Bookmark'}
        </button>
        {mock && !progress.mockAttempted ? (
          <button
            type="button"
            className="btn btn-ghost"
            onClick={() => {
              updateExercise(id, { mockAttempted: true, status: progress.status === 'unattempted' ? 'attempted' : progress.status })
              setRevealedMock(true)
              refresh()
            }}
          >
            I attempted this
          </button>
        ) : null}
        <button
          type="button"
          className="btn btn-ghost"
          onClick={() => {
            const next = !hintOpen
            setHintOpen(next)
            updateExercise(id, { hintRevealed: next, status: progress.status === 'unattempted' ? 'attempted' : progress.status })
            refresh()
          }}
        >
          {hintOpen ? 'Hide hint' : 'Reveal hint'}
        </button>
        <button
          type="button"
          className="btn btn-ghost"
          onClick={() => {
            const next = !solutionOpen
            setSolutionOpen(next)
            updateExercise(id, {
              solutionRevealed: next,
              status: next && exercise.format !== 'independent' && exercise.format !== 'timed' ? 'guided' : progress.status,
            })
            refresh()
          }}
        >
          {solutionOpen ? 'Hide solution' : 'Reveal solution'}
        </button>
      </div>
      {hintOpen ? (
        <Callout type="tip" title="Hint">
          <p>{exercise.hint}</p>
        </Callout>
      ) : null}
      {solutionOpen ? <SolutionBody exercise={exercise} /> : null}
    </article>
  )
}

function SolutionBody({ exercise }: { exercise: DsaExercise }) {
  return (
    <div className="dsa-solution">
      <p>
        <strong>Reasoning.</strong> {exercise.reasoning}
      </p>
      <p>
        <strong>Simple approach.</strong> {exercise.simpleApproach} {exercise.simpleCost}
      </p>
      <p>
        <strong>Improved approach.</strong> {exercise.improvedApproach}
      </p>
      <p>
        <strong>Invariant.</strong> {exercise.invariant}
      </p>
      <p>
        <strong>Trace.</strong> {exercise.trace}
      </p>
      <p>
        <strong>Complexity.</strong> {exercise.complexity}
      </p>
      <p>
        <strong>Edges.</strong> {exercise.edges}
      </p>
      <p>
        <strong>Debugging tip.</strong> {exercise.debugTip}
      </p>
      <p>
        <strong>Spoken explanation.</strong> {exercise.spoken}
      </p>
      {exercise.solutionCode ? (
        <CodeBlock code={exercise.solutionCode} language="python" title={`${exercise.id} solution`} classification="Standalone — Offline" />
      ) : null}
      <p>
        Canonical solution: <code>{exercise.solutionFile}</code>. Tests: <code>{exercise.testsFile}</code>.
      </p>
      <p>
        Related:{' '}
        {exercise.related.map((href) => (
          <Link key={href} to={href}>
            {href}
          </Link>
        ))}
      </p>
    </div>
  )
}

export function DayCompleteToggle({ day }: { day: number }) {
  const { state, refresh } = useDsaProgress()
  const done = state.days[String(day)]?.completed ?? false
  return (
    <button
      type="button"
      className="btn btn-primary"
      onClick={() => {
        const next = readDsaProgress()
        next.days[String(day)] = { completed: !done }
        writeDsaProgress(next)
        refresh()
      }}
    >
      {done ? `Day ${day} marked complete` : `Mark Day ${day} complete`}
    </button>
  )
}

export function ProgressSummary() {
  const { state } = useDsaProgress()
  const counts = useMemo(() => {
    const values = Object.values(state.exercises)
    return {
      independent: values.filter((item) => item.status === 'solved-independently').length,
      guided: values.filter((item) => item.status === 'guided').length,
      retry: values.filter((item) => item.status === 'retry').length,
      days: Object.values(state.days).filter((item) => item.completed).length,
    }
  }, [state])
  return (
    <p className="dsa-progress-summary">
      Days marked complete: {counts.days}/7. Independent solutions: {counts.independent}. Guided
      completions: {counts.guided}. Retry: {counts.retry}. Marking a day complete is not a graded
      submission.
    </p>
  )
}
