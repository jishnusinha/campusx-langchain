import { curriculum } from './curriculum'

export type LangSmithModule = {
  id: string
  path: string
  title: string
  short: string
  kicker: string
  description: string
  chapters: { id: string; label: string }[]
}

export const langsmithModules: LangSmithModule[] = [
  {
    id: 'P',
    path: '/langsmith/foundations',
    title: 'Module P — Observability foundations',
    short: 'P · Foundations',
    kicker: 'Chapters 61–64',
    description: 'Logs, metrics, traces, LangSmith setup, trace trees and safe identifiers.',
    chapters: [
      { id: 'ch-61', label: '61. Why observability' },
      { id: 'ch-62', label: '62. LangSmith setup' },
      { id: 'ch-63', label: '63. Trace trees' },
      { id: 'ch-64', label: '64. Names, tags and IDs' },
    ],
  },
  {
    id: 'Q',
    path: '/langsmith/tracing',
    title: 'Module Q — Debugging real AI workflows',
    short: 'Q · Tracing',
    kicker: 'Chapters 65–68',
    description: 'Chain latency, RAG ingestion versus query, agent loops and chat threads.',
    chapters: [
      { id: 'ch-65', label: '65. Chain latency' },
      { id: 'ch-66', label: '66. RAG traces' },
      { id: 'ch-67', label: '67. Agent traces' },
      { id: 'ch-68', label: '68. Chat threads' },
    ],
  },
  {
    id: 'R',
    path: '/langsmith/evaluation',
    title: 'Module R — Evaluation and LLMOps',
    short: 'R · Evaluation',
    kicker: 'Chapters 69–72',
    description: 'Golden datasets, evaluators, feedback, prompt versions and monitoring.',
    chapters: [
      { id: 'ch-69', label: '69. Golden datasets' },
      { id: 'ch-70', label: '70. Evaluators' },
      { id: 'ch-71', label: '71. Feedback and prompts' },
      { id: 'ch-72', label: '72. Monitoring and privacy' },
    ],
  },
  {
    id: 'S',
    path: '/langsmith/integrations',
    title: 'Module S — Applied agent integrations',
    short: 'S · Integrations',
    kicker: 'Chapters 73–76',
    description: 'Multi-tool chat, local MCP, PDF upload RAG, approval and subgraphs.',
    chapters: [
      { id: 'ch-73', label: '73. Tool chatbot' },
      { id: 'ch-74', label: '74. Local MCP' },
      { id: 'ch-75', label: '75. PDF upload RAG' },
      { id: 'ch-76', label: '76. Approval and subgraphs' },
    ],
  },
  {
    id: 'T',
    path: '/langsmith/memory',
    title: 'Module T — Memory engineering',
    short: 'T · Memory',
    kicker: 'Chapters 77–80',
    description: 'Context versus memory, SQLite durability, trimming and long-term stores.',
    chapters: [
      { id: 'ch-77', label: '77. Memory theory' },
      { id: 'ch-78', label: '78. Durable STM' },
      { id: 'ch-79', label: '79. Trim and summarize' },
      { id: 'ch-80', label: '80. Long-term store' },
    ],
  },
  {
    id: 'U',
    path: '/langsmith/projects',
    title: 'Module U — Projects and corrective RAG',
    short: 'U · Projects',
    kicker: 'Chapters 81–84',
    description: 'Planning workers, evidence export, three-way CRAG and the release capstone.',
    chapters: [
      { id: 'ch-81', label: '81. Planning workers' },
      { id: 'ch-82', label: '82. Research and export' },
      { id: 'ch-83', label: '83. Corrective RAG' },
      { id: 'ch-84', label: '84. Release capstone' },
    ],
  },
]

const MODULE_STARTS = [
  '# LangSmith Module P — Observability foundations',
  '# LangSmith Module Q — Debugging real AI workflows',
  '# LangSmith Module R — Evaluation and LLMOps',
  '# LangSmith Module S — Applied agent integrations',
  '# LangSmith Module T — Memory engineering',
  '# LangSmith Module U — Projects and corrective RAG',
]

const APPENDIX_START = '## LangSmith interview revision matrix'

function splitAt(source: string, marker: string) {
  const index = source.indexOf(marker)
  if (index < 0) throw new Error(`Missing LangSmith marker: ${marker}`)
  return index
}

export function getLangSmithOverviewMarkdown() {
  const source = curriculum.langsmithMarkdown
  const start = splitAt(source, '# LangSmith Module P')
  const appendix = splitAt(source, APPENDIX_START)
  return `${source.slice(0, start).trim()}\n\n${source.slice(appendix).trim()}`
}

export function getLangSmithModuleMarkdown(moduleId: string) {
  const source = curriculum.langsmithMarkdown
  const index = langsmithModules.findIndex((mod) => mod.id === moduleId)
  if (index < 0) throw new Error(`Unknown LangSmith module ${moduleId}`)
  const start = splitAt(source, MODULE_STARTS[index])
  const end =
    index < MODULE_STARTS.length - 1
      ? splitAt(source, MODULE_STARTS[index + 1])
      : splitAt(source, APPENDIX_START)
  return source.slice(start, end).trim()
}
