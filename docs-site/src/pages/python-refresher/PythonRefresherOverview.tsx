import { Link } from 'react-router-dom'
import { Callout } from '../../components/Callout'
import { DocHero, DocPager, FeatureGrid } from '../../components/DocPrimitives'
import {
  pythonRefresherDescription,
  pythonRefresherLessons,
  pythonRefresherPath,
  pythonRefresherTitle,
} from '../../lib/pythonRefresher'

export default function PythonRefresherOverview() {
  const lesson1 = pythonRefresherLessons[0]

  return (
    <>
      <DocHero
        kicker={pythonRefresherTitle}
        title="Python foundations before RAG coding interviews"
        subtitle={pythonRefresherDescription}
        toc={[
          { id: 'learning-goal', label: 'Learning goal' },
          { id: 'audience', label: 'Audience' },
          { id: 'prerequisites', label: 'Prerequisites' },
          { id: 'lesson-1', label: 'Lesson 1' },
        ]}
      />

      <section className="section" id="learning-goal">
        <h2>Learning goal</h2>
        <p>
          Read, explain and independently write the Python patterns used in RAG interviews: collections,
          retrieval helpers, Top-K ranking and Reciprocal Rank Fusion. This curriculum is a revision
          notebook for coding, not a RAG or LangGraph theory course.
        </p>
      </section>

      <section className="section" id="audience">
        <h2>Audience</h2>
        <p>
          Experienced JavaScript developers who are new to Python and preparing for RAG and LangGraph
          coding interviews. JavaScript comparisons stay next to the Python examples so each pattern
          has a familiar mental model.
        </p>
      </section>

      <section className="section" id="prerequisites">
        <h2>Prerequisites</h2>
        <ul>
          <li>Basic JavaScript programming knowledge.</li>
          <li>Python 3.11 or newer for the standalone examples.</li>
          <li>No API key, LangChain, NumPy, database or paid service is required for Lesson 1.</li>
        </ul>
        <Callout type="note" title="Separate from other Python modules">
          <p>
            This refresher is independent of the Syntax Guide and any DSA material. Use it when you
            need the interview coding patterns; use the Syntax Guide later as a searchable reference.
          </p>
        </Callout>
      </section>

      <section className="section" id="lesson-1">
        <h2>Lesson 1</h2>
        <p>
          Lesson 1 collects the completed Python foundations sessions: collections and loops, strings
          and sets, sorting and Top-K, then enumerate, zip, accumulation and order-preserving
          deduplication. The RRF capstone and revision clinic close the lesson.
        </p>
        <div className="home-actions">
          <Link className="btn btn-primary" to={lesson1.path}>
            Open Lesson 1 — Python Foundations for RAG Coding
          </Link>
        </div>
        <FeatureGrid
          items={[
            { title: 'Part 1', body: 'Collections, dictionaries, loops, comprehensions and tuple unpacking.' },
            { title: 'Part 2', body: 'Strings, sets, functions and a keyword-overlap retriever.' },
            { title: 'Part 3', body: 'Sorting, lambda functions, slicing and a robust Top-K function.' },
            { title: 'Part 4', body: 'enumerate, zip, dictionary accumulation and order-preserving deduplication.' },
          ]}
        />
        <div className="topic-grid" style={{ marginTop: '1.5rem' }}>
          {pythonRefresherLessons.map((lesson) => (
            <Link key={lesson.path} to={lesson.path} className="topic-card">
              <div className="num">{lesson.short}</div>
              <h3>{lesson.title}</h3>
              <p>{lesson.description}</p>
            </Link>
          ))}
        </div>
      </section>

      <DocPager path={pythonRefresherPath} />
    </>
  )
}
