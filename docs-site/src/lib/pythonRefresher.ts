import lesson1Markdown from '../content/python-refresher/lesson-1.md?raw'
import { parseMarkdown } from './markdown'

export const pythonRefresherPath = '/python-refresher'
export const pythonRefresherTitle = 'Python Refresher for AI Engineering'
export const pythonRefresherDescription =
  'Python foundations for experienced JavaScript developers preparing for RAG and LangGraph coding interviews. Keywords: RRF, Python, sets, Top-K, lambda, retrieve.'

export type PythonRefresherLesson = {
  id: string
  slug: string
  path: string
  title: string
  short: string
  description: string
  markdown: string
}

export const pythonRefresherLessons: PythonRefresherLesson[] = [
  {
    id: 'PR1',
    slug: 'lesson-1',
    path: '/python-refresher/lesson-1',
    title: 'Lesson 1 — Python Foundations for RAG Coding',
    short: 'Lesson 1',
    description:
      'Collections, strings, sets, retrieve, sorting, lambda, Top-K, enumerate, zip and Reciprocal Rank Fusion (RRF).',
    markdown: lesson1Markdown,
  },
]

export function getPythonRefresherLesson(slug: string) {
  return pythonRefresherLessons.find((lesson) => lesson.slug === slug)
}

export function getPythonRefresherLessonToc(markdown: string) {
  return parseMarkdown(markdown).flatMap((block) =>
    block.type === 'h2' ? [{ id: block.id, label: block.text }] : [],
  )
}
