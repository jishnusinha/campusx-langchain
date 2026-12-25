import { Navigate, useParams } from 'react-router-dom'
import { Callout } from '../../components/Callout'
import { DocHero, DocPager } from '../../components/DocPrimitives'
import {
  getPythonRefresherLesson,
  getPythonRefresherLessonToc,
  pythonRefresherLessons,
  pythonRefresherTitle,
} from '../../lib/pythonRefresher'
import { PythonRefresherMarkdown } from './PythonRefresherMarkdown'

export default function PythonRefresherLessonPage() {
  const { lessonSlug } = useParams()
  const lesson = lessonSlug ? getPythonRefresherLesson(lessonSlug) : pythonRefresherLessons[0]
  if (!lesson) return <Navigate to="/python-refresher" replace />

  const toc = getPythonRefresherLessonToc(lesson.markdown)

  return (
    <>
      <DocHero
        kicker={`${pythonRefresherTitle} · ${lesson.short}`}
        title={lesson.title}
        subtitle={lesson.description}
        toc={toc}
      />
      <Callout type="info" title="How to use this lesson">
        <p>
          Jump to a part, the RRF capstone or the revision clinic from On this page. Standalone
          snippets run offline with Python 3.11+. Hints and solutions stay in the lesson and can be
          revealed when you want to check your work.
        </p>
      </Callout>
      <PythonRefresherMarkdown markdown={lesson.markdown} hideFirstH1 />
      <DocPager path={lesson.path} />
    </>
  )
}
