import { Link } from 'react-router-dom'
import { DocHero, Section } from '../../components/DocPrimitives'
import { Callout } from '../../components/Callout'
import {
  dsaDayPages,
  dsaDurationLabel,
  dsaLearningGoals,
  dsaPath,
  dsaPythonVersion,
  dsaReferencePages,
  dsaTitle,
} from '../../lib/dsaWithPython'
import { readDsaProgress } from '../../lib/dsaProgress'
import { DsaPager, ProgressSummary } from '../../dsa-with-python/components'

export default function DsaOverview() {
  const progress = readDsaProgress()
  const resume = progress.lastPath || `${dsaPath}/day-1`

  return (
    <article className="dsa-page">
      <DocHero
        kicker={`${dsaTitle} · ${dsaDurationLabel}`}
        title={dsaTitle}
        subtitle="An intensive seven-day foundation for an experienced JavaScript developer who already knows basic Python syntax. The two tests of success are reconstructing a real snippet from this site and explaining, implementing and testing an interview solution under time pressure."
        toc={[
          { id: 'diagnostic', label: 'Diagnostic' },
          { id: 'setup', label: 'Setup' },
          { id: 'outcomes', label: 'Outcomes' },
          { id: 'days', label: 'Seven days' },
          { id: 'study', label: 'Two ways to study' },
        ]}
      />

      <Section id="diagnostic" title="Short diagnostic">
        <p>
          Before Day 1, predict the Python results of <code>[] or &quot;fallback&quot;</code>,{' '}
          <code>-7 // 3</code>, and <code>bool([])</code>. The full diagnostic sits inside Day 1.
        </p>
        <div className="home-actions">
          <Link className="btn btn-primary" to={`${dsaPath}/day-1`}>
            Start Day 1
          </Link>
          <Link className="btn btn-ghost" to={resume}>
            Resume
          </Link>
        </div>
        <ProgressSummary />
      </Section>

      <Section id="setup" title="Setup">
        <p>
          Use Python {dsaPythonVersion} or another 3.12 interpreter. Create a virtual environment,
          install the lab requirements, and run the offline tests. No API key is required.
        </p>
        <Callout type="note" title="Local only">
          <p>
            Labs live in <code>examples/dsa-with-python</code>. The site never executes your code and
            never downloads a Python runtime.
          </p>
        </Callout>
      </Section>

      <Section id="outcomes" title="Realistic outcomes">
        <ul>
          {dsaLearningGoals.map((goal) => (
            <li key={goal}>{goal}</li>
          ))}
        </ul>
        <p>
          Seven days can build a working foundation. They do not promise interview success or
          coverage of every algorithm.
        </p>
      </Section>

      <Section id="days" title="Seven-day list">
        <div className="topic-grid">
          {dsaDayPages.map((page) => (
            <Link key={page.path} to={page.path} className="topic-card">
              <div className="num">
                {page.minutes} min
                {progress.days[String(page.day)]?.completed ? ' · marked complete' : ''}
              </div>
              <h3>{page.title}</h3>
              <p>{page.description}</p>
            </Link>
          ))}
        </div>
      </Section>

      <Section id="study" title="Two ways to study">
        <p>Follow the daily path from Day 1 to Day 7, or use the reference pages for a quick lookup.</p>
        <div className="topic-grid">
          {dsaReferencePages.map((page) => (
            <Link key={page.path} to={page.path} className="topic-card">
              <div className="num">Reference</div>
              <h3>{page.title}</h3>
              <p>{page.description}</p>
            </Link>
          ))}
        </div>
      </Section>

      <DsaPager path={dsaPath} />
    </article>
  )
}
