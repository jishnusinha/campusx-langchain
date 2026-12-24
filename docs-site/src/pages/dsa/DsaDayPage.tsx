import { Link, useParams } from 'react-router-dom'
import { DocHero, Section } from '../../components/DocPrimitives'
import { Callout } from '../../components/Callout'
import { CodeBlock } from '../../components/CodeBlock'
import {
  dsaDay1to6Blocks,
  dsaDay7Blocks,
  dsaDayMinutes,
  dsaPath,
  dsaTitle,
} from '../../lib/dsaWithPython'
import { dayLessons } from '../../dsa-with-python/lessons'
import { exercisesForDay } from '../../dsa-with-python/exercises'
import {
  ComparePanels,
  DayCompleteToggle,
  DsaPager,
  ExerciseCard,
  HiddenAnswer,
  TimeBudget,
} from '../../dsa-with-python/components'

export default function DsaDayPage() {
  const params = useParams()
  const slug = params.slug ?? ''
  const dayNumber = Number(slug.replace('day-', ''))
  const lesson = dayLessons.find((item) => item.day === dayNumber)

  if (!lesson) {
    return (
      <>
        <DocHero
          kicker={dsaTitle}
          title="Unknown DSA with Python day"
          subtitle="Days run from day-1 through day-7. This slug is not part of the module."
        />
        <p>
          <Link to={dsaPath}>Return to the DSA with Python overview</Link>
        </p>
      </>
    )
  }

  const blocks = lesson.day === 7 ? dsaDay7Blocks : dsaDay1to6Blocks
  const exercises = exercisesForDay(lesson.day)
  const toc = [
    { id: 'budget', label: 'Time budget' },
    { id: 'recall', label: 'Recall' },
    { id: 'core', label: 'Core' },
    { id: 'compare', label: 'JS comparison' },
    { id: 'practice', label: 'Practice' },
    { id: 'finish', label: 'Finish today' },
    { id: 'reference', label: 'Reference' },
  ]

  return (
    <article className="dsa-page">
      <DocHero
        kicker={`${dsaTitle} · ${dsaDayMinutes} min`}
        title={lesson.title}
        subtitle={lesson.subtitle}
        toc={toc}
      />

      <Section id="budget" title="Time budget">
        <p>
          Required work is {dsaDayMinutes} minutes. You may finish in one sitting or two shorter
          sessions. Optional reference material is outside this estimate.
        </p>
        <TimeBudget blocks={blocks} />
      </Section>

      <Section id="recall" title="Recall or diagnostic · 15 min">
        <p>{lesson.recall}</p>
      </Section>

      <Section id="core" title="Core">
        {lesson.core.map((block) => (
          <div key={block.id} id={block.id}>
            <h3>{block.title}</h3>
            {block.paragraphs.map((paragraph) => (
              <p key={paragraph}>{paragraph}</p>
            ))}
            {block.code?.map((snippet) => (
              <CodeBlock
                key={snippet.title}
                title={snippet.title}
                language={snippet.language ?? 'python'}
                classification={snippet.classification ?? 'Standalone — Offline'}
                code={snippet.code}
              />
            ))}
          </div>
        ))}
      </Section>

      <Section id="compare" title="JavaScript comparison and dry run">
        <ComparePanels js={lesson.compare.js} py={lesson.compare.py} />
        <p>{lesson.compare.note}</p>
        <div className="table-wrap">
          <table className="compare-table">
            <caption>{lesson.trace.caption}</caption>
            <thead>
              <tr>
                {lesson.trace.headers.map((header) => (
                  <th key={header}>{header}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {lesson.trace.rows.map((row) => (
                <tr key={row.join('-')}>
                  {row.map((cell) => (
                    <td key={cell}>{cell}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div id="predict">
          <h3>Predict the output</h3>
          <p>{lesson.predict.question}</p>
          <HiddenAnswer id={`day-${lesson.day}-predict-answer`} title="Show the predicted result">
            <p>{lesson.predict.answer}</p>
          </HiddenAnswer>
        </div>
        <div id="debug">
          <h3>Debugging or fill-in</h3>
          <p>{lesson.debug.prompt}</p>
          <HiddenAnswer id={`day-${lesson.day}-debug-answer`} title="Show the repair">
            <p>{lesson.debug.answer}</p>
          </HiddenAnswer>
        </div>
        <div id="rewrite">
          <h3>JavaScript to Python rewrite</h3>
          <CodeBlock code={lesson.rewrite.js} language="javascript" title="JavaScript starter" classification="Illustrative Excerpt" />
          <p>{lesson.rewrite.task}</p>
          <HiddenAnswer id={`day-${lesson.day}-rewrite-answer`} title="Show one correct rewrite">
            <p>{lesson.rewrite.answer}</p>
          </HiddenAnswer>
        </div>
      </Section>

      <Section id="practice" title="Practice">
        <p>
          Days 1–6 use two independent 20-minute attempts, one 10-minute guided trace and one
          10-minute completion. Day 7 uses four timed attempts. If you stall, reveal a hint, finish
          the trace, and mark the item for retry.
        </p>
        {exercises.map((exercise) => (
          <ExerciseCard key={exercise.id} id={exercise.id} mock={lesson.day === 7 && exercise.kind === 'dsa'} />
        ))}
        {lesson.day === 7 ? <Day7Scoring /> : null}
      </Section>

      <Section id="finish" title="Finish today">
        <p>
          Stop here if the required blocks are done. The exit test is closed-book. Marking the day
          complete does not grade the work.
        </p>
        <div id="exit">
          <p>{lesson.exit.prompt}</p>
          <HiddenAnswer id={`day-${lesson.day}-exit-answer`} title="Show the exit answer">
            <p>{lesson.exit.answer}</p>
          </HiddenAnswer>
        </div>
        <DayCompleteToggle day={lesson.day} />
      </Section>

      <Section id="reference" title="Optional reference">
        <Callout type="note" title="Outside today\'s estimate">
          <p>These notes are optional. They do not count toward daily progress.</p>
        </Callout>
        <ul>
          {lesson.reference.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
        <p>
          Continue with <Link to={`${dsaPath}/practice`}>practice filters</Link> or{' '}
          <Link to={`${dsaPath}/templates`}>templates</Link>.
        </p>
      </Section>

      <DsaPager path={`${dsaPath}/day-${lesson.day}`} />
    </article>
  )
}

function Day7Scoring() {
  return (
    <div id="scoring">
      <h3>Scoring and revision · 20 min</h3>
      <p>Target 80/100. Partial credit needs correct reasoning, tests or a stated complexity.</p>
      <div className="table-wrap">
        <table className="compare-table">
          <thead>
            <tr>
              <th>Area</th>
              <th>Points</th>
              <th>Partial credit</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Python semantics, five Day 1–6 checkpoints</td>
              <td>15</td>
              <td>3 points each for a correct prediction or explanation</td>
            </tr>
            <tr>
              <td>Collection and idiom checkpoints</td>
              <td>15</td>
              <td>3 points each; guided completions earn at most half</td>
            </tr>
            <tr>
              <td>A13 decoder</td>
              <td>20</td>
              <td>5 points per snippet for input, output and one failure case</td>
            </tr>
            <tr>
              <td>P25–P28</td>
              <td>25</td>
              <td>5, 8, 6 and 6. Tests and complexity recover partial credit</td>
            </tr>
            <tr>
              <td>A14 capstone</td>
              <td>25</td>
              <td>5 points for each of the five pipeline steps</td>
            </tr>
          </tbody>
        </table>
      </div>
      <ul>
        <li>
          <Link to={`${dsaPath}/day-1#aliasing`}>Revise aliasing and equality</Link>
        </li>
        <li>
          <Link to={`${dsaPath}/day-2#hashing`}>Revise Two Sum lookup order</Link>
        </li>
        <li>
          <Link to={`${dsaPath}/day-5#windows`}>Revise prefix counts</Link>
        </li>
        <li>
          <Link to={`${dsaPath}/day-6#search`}>Revise BFS visit-on-enqueue</Link>
        </li>
      </ul>
    </div>
  )
}
